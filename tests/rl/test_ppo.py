"""PPO (T4.2) e league (T4.3): GAE lungo le catene dei giocatori, maschera, avversari del pool,
un'iterazione completa."""
import copy
import itertools
import json

import numpy as np
import pytest
import root_rs
import torch

from rl.env import DATA
from rl.ppo import (ALL_FACTIONS, FACTIONS, MIN_REACH, REACH, Config, FactionNets, ParallelPlay, SelfPlay, checkpoint,
                    evaluate, faction_of, gae, load, make_model, make_policy, new_game, normalize_advantages, outcome,
                    player_of, tables, train, update, viewer_faction, worker_config)

ALL = tuple(range(len(FACTIONS)))


def test_gae_follows_each_player_chain():
    # decisioni alternate: 0 e 2 del giocatore A, 1 e 3 del giocatore B; A vince alla 2, B perde alla 3
    reward = np.array([0.0, 0.0, 1.0, -1.0], np.float32)
    value = np.array([0.5, -0.5, 0.8, -0.8], np.float32)
    next_ = np.array([2, 3, -1, -1])
    done = np.array([False, False, True, True])
    adv, ret = gae(reward, value, next_, done, np.zeros(4, np.float32), gamma=1.0, lam=1.0)
    assert np.allclose(ret, [1.0, -1.0, 1.0, -1.0])
    # catena aperta: si usa il valore di bootstrap
    adv, _ = gae(np.zeros(1, np.float32), np.zeros(1, np.float32), np.array([-1]), np.array([False]),
                 np.array([0.25], np.float32), gamma=1.0, lam=1.0)
    assert np.allclose(adv, [0.25])


def test_policy_never_samples_a_masked_action():
    play = SelfPlay(Config(envs=1, steps=1))
    g = play.games[0]
    model = make_policy(g, hidden=16)
    clearings, global_ = g.observe(g.decider)
    mask = g.action_mask()
    logits, _ = model(torch.as_tensor(clearings)[None], torch.as_tensor(global_)[None],
                      torch.as_tensor(mask)[None].bool(), torch.as_tensor(g.adjacency())[None])
    samples = torch.distributions.Categorical(logits=logits).sample((1000,)).flatten().numpy()
    assert mask[samples].all()


def test_clearing_choice_depends_on_the_global_features():
    # stesse radure, contesto globale diverso: deve cambiare l'ordine relativo delle radure. Con una
    # testa lineare la differenza è zero (il contesto si cancella nel softmax) per ogni
    # inizializzazione; con l'MLP almeno una di cinque la mostra
    gaps = []
    for seed in range(5):
        torch.manual_seed(seed)
        play = SelfPlay(Config(envs=1, steps=1))
        g = play.games[0]
        model = make_policy(g, hidden=16)
        clearings, global_ = g.observe(g.decider)
        c, n = root_rs.Game.CLEARING_ACTIONS, root_rs.Game.MAX_NODES
        mask = torch.ones(1, g.action_space_size, dtype=torch.bool)
        rows = []
        adj = torch.as_tensor(g.adjacency())[None]
        for glob in (global_, np.random.default_rng(0).random(global_.shape, np.float32)):
            logits, _ = model(torch.as_tensor(clearings)[None], torch.as_tensor(glob)[None], mask, adj)
            per_clearing = logits[0, c:c + n]
            rows.append(per_clearing - per_clearing.mean())
        gaps.append(float((rows[0] - rows[1]).abs().max()))
    assert max(gaps) > 1e-5


def test_collected_chains_and_rewards_are_consistent():
    cfg = Config(envs=4, steps=1500, shaping=0.0, hidden=16, league=0.0)
    play = SelfPlay(cfg)
    b = play.collect(make_policy(play.games[0], cfg.hidden))
    assert play.finished, "una partita casuale a 4 dura meno di 1500 decisioni"
    # senza shaping la ricompensa c'è solo a fine partita: +1 o -1/3, in coalizione +1/2 o -1/2
    assert set(np.unique(b["reward"][~b["done"]])) <= {0.0}
    finals = np.unique(b["reward"][b["done"]])
    assert all(np.isclose(r, [1.0, 0.5, -1 / 3, -1 / 2]).any() for r in finals)
    # una decisione finale per giocatore in ogni partita finita
    assert b["done"].sum() == len(FACTIONS) * len(play.finished)
    linked = b["next"][b["next"] >= 0]
    assert len(set(linked)) == len(linked) and (linked > np.flatnonzero(b["next"] >= 0)).all()


def test_truncated_games_are_bootstrapped_not_ended():
    # al tetto di decisioni non c'è fine partita: niente ±1/0 finale, si stima il valore
    # 200 decisioni: abbastanza perché tutti e 4 i giocatori abbiano deciso almeno una volta
    cfg = Config(envs=2, steps=500, max_decisions=200, shaping=0.5, hidden=16, league=0.0)
    play = SelfPlay(cfg)
    b = play.collect(make_policy(play.games[0], cfg.hidden))
    assert play.finished and all(w is None for w, *_ in play.finished)
    assert not b["done"].any()
    ends = np.flatnonzero(b["next"] < 0)
    assert len(ends) == len(FACTIONS) * (len(play.finished) + cfg.envs)
    assert (b["boot"][ends] != 0).all()


def test_league_games_record_only_the_learner():
    # tutte le partite contro il pool: Random, Greedy e uno snapshot della rete
    cfg = Config(envs=6, steps=800, shaping=0.0, hidden=16, league=1.0)
    play = SelfPlay(cfg)
    model = make_policy(play.games[0], cfg.hidden)
    play.snapshot(model)
    play.opponent = [play._draw() for _ in play.games]
    b = play.collect(model)
    assert play.finished and all(s is not None for _, _, s, _ in play.finished)
    # una sola catena per partita: una fine per partita vinta (le troncate restano aperte), più una
    # aperta per partita in corso
    assert b["done"].sum() == sum(w is not None for w, *_ in play.finished)
    assert (b["next"] < 0).sum() == len(play.finished) + cfg.envs
    # gli avversari giocano tutti gli altri seggi; il learner prende un premio solo se ha vinto
    learner_wins = sum(w is not None and s in w for w, _, s, _ in play.finished)
    assert (b["reward"][b["done"]] > 0).sum() == learner_wins


def test_turn_order_is_random_in_training_and_rotates_in_evaluation():
    # Law 5.1.1: chi inizia si sceglie a caso; la fazione di ogni giocatore è nell'osservazione
    play = SelfPlay(Config(envs=16, steps=1, hidden=16))
    assert all(sorted(o) == list(ALL) for o in play.order) and len({o[0] for o in play.order}) > 1
    for g, order in zip(play.games, play.order):
        for p in range(g.num_players):
            faction = int(np.argmax(g.observe(p)[1][1:1 + len(FACTIONS)]))  # one-hot della propria fazione
            assert faction == faction_of(p, order) and player_of(faction, order) == p
    # in valutazione il learner occupa a turno ogni posto dell'ordine di turno
    cfg = Config(hidden=16, record_games=len(FACTIONS), max_decisions=50)
    recorded: list[dict] = []
    evaluate(make_policy(play.games[0], cfg.hidden), cfg, games=len(FACTIONS), record=recorded)
    for k, game in enumerate(recorded):
        faction, n = divmod(k, len(FACTIONS))
        assert game["learner_seat"] == n and game["factions"][n] == FACTIONS[faction]
        assert sorted(game["factions"]) == sorted(FACTIONS)


def test_digital_sympathy_vp_reaches_training_and_evaluation_games(monkeypatch):
    # T4.10: punti Simpatia del gioco digitale (Law 8.4.2.III di default) sia nelle partite di
    # training sia in quelle di valutazione, da cui si sceglie `best.pt`
    import rl.ppo as ppo

    assert not any(g.digital_sympathy_vp for g in SelfPlay(Config(envs=2, steps=1, hidden=16)).games)
    cfg = Config(envs=2, steps=1, hidden=16, max_decisions=5, digital_sympathy_vp=True)
    play = SelfPlay(cfg)
    assert all(g.digital_sympathy_vp for g in play.games)
    seen: list[bool] = []

    def spy(*args, **kwargs):
        g = new_game(*args, **kwargs)
        seen.append(g.digital_sympathy_vp)
        return g

    monkeypatch.setattr(ppo, "new_game", spy)
    recorded: list[dict] = []
    evaluate(make_policy(play.games[0], cfg.hidden), cfg, games=1, record=recorded)
    assert len(seen) == len(FACTIONS) and all(seen)
    # il record dice al viewer (tools/training/net_viewer.py) con che regola rigiocare la partita
    assert len(recorded) == len(FACTIONS) and all(r["digital_sympathy_vp"] for r in recorded)


def test_snapshots_are_frozen_copies_in_a_bounded_pool():
    cfg = Config(envs=1, steps=1, hidden=16, pool_size=2)
    play = SelfPlay(cfg)
    model = make_policy(play.games[0], cfg.hidden)
    play.snapshot(model)
    play.snapshot(model)
    play.rate["snapshot1"] = [1.0] * len(FACTIONS)  # battuto sempre da ogni fazione: non serve più
    play.snapshot(model)
    assert list(play.snapshots) == ["snapshot2", "snapshot3"] and "snapshot1" not in play.rate
    frozen = play.snapshots["snapshot3"]
    assert not any(p.requires_grad for p in frozen.parameters())
    with torch.no_grad():
        next(model.parameters()).add_(1.0)
    assert not torch.equal(next(model.parameters()), next(frozen.parameters()))


def test_pfsp_prefers_even_opponents_and_the_seat_that_is_behind():
    cfg = Config(factions="marquise,eyrie", envs=1, steps=1, hidden=16, league=1.0, fixed_share=0.25)
    play = SelfPlay(cfg)
    model = make_policy(play.games[0], cfg.hidden)
    play.snapshot(model)
    play.snapshot(model)
    # il learner batte sempre snapshot1 da entrambi i seggi, snapshot2 metà delle volte;
    # da Eyrie (seggio 1) vince meno contro tutti
    play.rate.update(random=[1.0, 0.6, 0, 0], greedy=[0.9, 0.3, 0, 0], snapshot1=[1.0, 1.0, 0, 0],
                     snapshot2=[0.5, 0.5, 0, 0])
    draws = [play._draw() for _ in range(4000)]
    names = [name for _, name, _ in draws]
    fixed = sum(n in play.fixed for n in names) / len(names)
    assert 0.2 < fixed < 0.3
    assert names.count("snapshot2") > 10 * names.count("snapshot1")
    eyrie = sum(learner == 1 for learner, _, _ in draws) / len(draws)
    assert 0.6 < eyrie <= 0.8


def test_one_training_iteration_and_checkpoint(tmp_path):
    cfg = Config(envs=4, steps=32, iterations=1, minibatches=2, hidden=16, eval_games=2, save_every=1)
    model = train(cfg, tmp_path)
    assert (tmp_path / "it00001.pt").is_file()
    loaded, loaded_cfg = load(tmp_path / "latest.pt")
    assert loaded_cfg == cfg
    for a, b in zip(model.state_dict().values(), loaded.state_dict().values()):
        assert torch.equal(a, b)
    rates = evaluate(loaded, cfg, games=2)
    assert len(rates) == len(FACTIONS) and all(0.0 <= r <= 1.0 for r in rates)


def test_metrics_and_recorded_games_replay_exactly(tmp_path):
    cfg = Config(envs=4, steps=32, iterations=2, eval_every=2, minibatches=2, hidden=16, eval_games=1,
                 record_games=1, max_decisions=300, random_suits=True)
    train(cfg, tmp_path)
    rows = [json.loads(line) for line in (tmp_path / "metrics.jsonl").read_text().splitlines()]
    assert [r["iteration"] for r in rows] == [1, 2] and "vs_greedy" in rows[1] and "vs_greedy" not in rows[0]
    # tools/training/progress.py: totale atteso scritto all'avvio
    assert json.loads((tmp_path / "progress.json").read_text()) == {"total": 2, "unit": "iterazioni"}
    files = sorted((tmp_path / "games").iterdir())
    assert [f.name for f in files] == [f"it00002_{k}.json" for k in range(len(FACTIONS))]
    assert (tmp_path / "best.pt").is_file() and len(rows[1]["league_by_seat"]) == len(FACTIONS)
    assert not list(tmp_path.glob("it*.pt"))  # save_every = 50 > 2 iterazioni
    map_json = (DATA / "maps" / f"{cfg.map_name}.json").read_text()
    cards_json = (DATA / "cards" / "base.json").read_text()
    for f in files:
        game = json.loads(f.read_text())
        g = new_game(map_json, cards_json, game["seed"], game["random_suits"],
                     [FACTIONS.index(f) for f in game["factions"]])
        for s in game["steps"]:
            assert (g.decider == game["learner_seat"]) == s["learner"]
            if s["learner"]:
                assert s["top"][0][0] == s["action"] and g.action_mask()[[a for a, _ in s["top"]]].all()
            g.step(s["action"])
            g.resolve_chances()
        assert g.winner == game["winner"] and g.winners == game["winners"]
        assert [g.vp(p) for p in range(g.num_players)] == game["vp"]


def test_update_returns_finite_losses():
    cfg = Config(envs=4, steps=32, minibatches=2, epochs=1, hidden=16)
    play = SelfPlay(cfg)
    model = make_policy(play.games[0], cfg.hidden)
    stats = update(model, torch.optim.Adam(model.parameters()), play.collect(model), cfg)
    assert all(np.isfinite(v) for v in stats.values())


def test_viewer_faction_is_read_from_the_observation():
    map_json = (DATA / "maps" / "fall.json").read_text()
    cards_json = (DATA / "cards" / "base.json").read_text()
    for order in ((0, 1), (1, 0), (2, 3, 0, 1), (3, 1, 0, 2), (4, 5, 0, 6), (7, 0, 8, 9, 1)):
        g = new_game(map_json, cards_json, 0, order=order)
        for viewer in range(g.num_players):
            _, global_ = g.observe(viewer)
            assert int(viewer_faction(torch.as_tensor(global_)[None])) == faction_of(viewer, order)


def test_faction_heads_are_separate():
    # cambiare la testa dell'Eyrie non tocca le uscite della Marquise, e viceversa
    torch.manual_seed(0)
    map_json = (DATA / "maps" / "fall.json").read_text()
    cards_json = (DATA / "cards" / "base.json").read_text()
    g = new_game(map_json, cards_json, 0)
    model = make_policy(g, hidden=16, heads=len(FACTIONS))
    obs = [g.observe(player_of(f, ALL)) for f in ALL]
    clearings = torch.as_tensor(np.stack([o[0] for o in obs]))
    global_ = torch.as_tensor(np.stack([o[1] for o in obs]))
    mask = torch.ones(len(obs), g.action_space_size, dtype=torch.bool)
    adj = torch.as_tensor(np.stack([g.adjacency()] * len(obs)))
    before = model(clearings, global_, mask, adj)
    with torch.no_grad():
        for head in (model.logits[1], model.clearing_logit[1], model.value[1]):
            for param in head.parameters():
                param.add_(1.0)
    after = model(clearings, global_, mask, adj)
    for out_before, out_after in zip(before, after):
        assert torch.equal(out_before[0], out_after[0])
        assert not torch.allclose(out_before[1], out_after[1])


def test_advantages_normalized_per_faction():
    adv = torch.tensor([1.0, 3.0, 100.0, 300.0, 200.0])
    faction = torch.tensor([0, 0, 1, 1, 1])
    out = normalize_advantages(adv, faction, by_faction=True)
    for f in (0, 1):
        assert abs(float(out[faction == f].mean())) < 1e-6
        assert abs(float(out[faction == f].std()) - 1.0) < 1e-5
    # senza il flag: una sola media e deviazione su tutto il minibatch, come prima
    pooled = normalize_advantages(adv, faction, by_faction=False)
    assert torch.allclose(pooled, (adv - adv.mean()) / (adv.std() + 1e-8))


def test_faction_experiments_train_and_reload(tmp_path):
    cfg = Config(envs=2, steps=8, iterations=1, minibatches=2, epochs=1, hidden=16, eval_every=1, eval_games=1,
                 max_decisions=50, faction_heads=True, faction_adv_norm=True)
    train(cfg, tmp_path)
    model, loaded_cfg = load(tmp_path / "latest.pt")
    assert loaded_cfg.faction_heads and len(model.value) == len(FACTIONS)


def test_faction_nets_share_no_parameters():
    # ogni riga passa solo dalla rete della sua fazione: in avanti e all'indietro
    torch.manual_seed(0)
    map_json = (DATA / "maps" / "fall.json").read_text()
    cards_json = (DATA / "cards" / "base.json").read_text()
    g = new_game(map_json, cards_json, 0)
    model = FactionNets([make_policy(g, hidden=16) for _ in FACTIONS])
    obs = [g.observe(player_of(f, ALL)) for f in ALL]
    clearings = torch.as_tensor(np.stack([o[0] for o in obs]))
    global_ = torch.as_tensor(np.stack([o[1] for o in obs]))
    mask = torch.ones(len(obs), g.action_space_size, dtype=torch.bool)
    adj = torch.as_tensor(np.stack([g.adjacency()] * len(obs)))
    for f, net in enumerate(model.nets):
        logits, value = net(clearings[f:f + 1], global_[f:f + 1], mask[f:f + 1], adj[f:f + 1])
        out = model(clearings, global_, mask, adj)
        assert torch.allclose(out[0][f], logits[0]) and torch.allclose(out[1][f], value[0])
    model.zero_grad()
    logits, value = model(clearings[:1], global_[:1], mask[:1], adj[:1])  # solo la Marquise
    (logits.sum() + value.sum()).backward()
    assert all(p.grad is not None for p in model.nets[0].parameters())
    assert all(p.grad is None for p in model.nets[1].parameters())


def test_faction_nets_train_against_snapshots_and_reload(tmp_path):
    # league senza Random/Greedy: dalla seconda iterazione il learner gioca contro uno snapshot
    cfg = Config(envs=2, steps=8, iterations=2, minibatches=2, epochs=1, hidden=16, eval_every=1, eval_games=1,
                 max_decisions=50, faction_nets=True, league=1.0, fixed_share=0.0, snapshot_every=1)
    train(cfg, tmp_path)
    model, loaded_cfg = load(tmp_path / "latest.pt")
    assert loaded_cfg.faction_nets and isinstance(model, FactionNets) and len(model.nets) == len(FACTIONS)


def test_final_reward_is_zero_sum_and_split_in_coalition():
    # 4 giocatori: +1 al vincitore, -1/3 agli altri; con 2 giocatori ±1 come prima
    assert [outcome(p, [2], 4) for p in range(4)] == [-1 / 3, -1 / 3, 1.0, -1 / 3]
    assert np.isclose(sum(outcome(p, [2], 4) for p in range(4)), 0)
    assert [outcome(p, [1], 2) for p in range(2)] == [-1.0, 1.0]
    # Law 9.2.8: il Vagabondo in coalizione vince col partner, il +1 si divide fra i vincitori
    # e il -1 fra gli sconfitti
    assert [outcome(p, [0, 3], 4) for p in range(4)] == [0.5, -0.5, -0.5, 0.5]
    assert np.isclose(sum(outcome(p, [0, 3], 4) for p in range(4)), 0)


def test_two_faction_games_still_work():
    cfg = Config(factions="marquise,eyrie", envs=2, steps=600, shaping=0.0, hidden=16, league=0.0)
    play = SelfPlay(cfg)
    b = play.collect(make_policy(play.games[0], cfg.hidden))
    assert all(sorted(o) == [0, 1] for o in play.order) and play.games[0].num_players == 2
    assert set(np.unique(b["reward"][b["done"]])) <= {-1.0, 1.0}


FOUR = "marquise,eyrie,alliance,vagabond"


def test_tuber_opponent_takes_its_share_of_league_games_with_a_fresh_ai_each():
    # la TuberAi ricorda il piano di turno: un'istanza nuova per ogni partita
    cfg = Config(factions=FOUR, envs=1, steps=1, hidden=16, league=1.0, tuber_opponent="hard", tuber_share=0.5)
    play = SelfPlay(cfg)
    play.snapshot(make_policy(play.games[0], cfg.hidden))
    draws = [play._draw() for _ in range(2000)]
    tuber = [o for _, name, o in draws if name == "tuber"]
    assert 0.45 < len(tuber) / len(draws) < 0.55
    assert all(isinstance(o, root_rs.TuberAi) and o.level == "hard" for o in tuber)
    assert len({id(o) for o in tuber[:50]}) == 50
    assert "tuber" in play.rate


def test_evaluate_against_the_tuber_ai_is_reproducible():
    cfg = Config(factions=FOUR, envs=1, steps=1, hidden=16, max_decisions=400)
    model = make_policy(SelfPlay(cfg).games[0], cfg.hidden)
    a = evaluate(model, cfg, root_rs.TuberAi("hard", seed=5), games=2)
    b = evaluate(model, cfg, root_rs.TuberAi("hard", seed=5), games=2)
    assert a == b and len(a) == 4 and all(0.0 <= r <= 1.0 for r in a)


def test_training_with_the_tuber_ai_selects_best_on_it(tmp_path):
    cfg = Config(factions=FOUR, envs=4, steps=32, iterations=2, eval_every=1, minibatches=2, hidden=16,
                 eval_games=1, max_decisions=300, tuber_opponent="hard", tuber_share=0.5)
    train(cfg, tmp_path)
    rows = [json.loads(line) for line in (tmp_path / "metrics.jsonl").read_text().splitlines()]
    assert all(len(r["vs_tuber"]) == 4 and "vs_greedy" in r for r in rows)
    best = torch.load(tmp_path / "best.pt", weights_only=True)["iteration"]
    means = [np.mean(r["vs_tuber"]) for r in rows]
    assert best == 1 + int(np.argmax(means))


def test_mixed_opponents_and_train_factions_specialist(tmp_path):
    cfg = Config(
        factions=FOUR,
        train_factions="vagabond",
        envs=4,
        steps=32,
        iterations=2,
        eval_every=2,
        minibatches=2,
        hidden=16,
        eval_games=1,
        max_decisions=200,
        tuber_opponent="mix",
        tuber_share=0.5,
        mixed_opponents=True,
        lr_min_frac=0.2,
    )
    train(cfg, tmp_path)
    assert (tmp_path / "best.pt").is_file()
    assert (tmp_path / "best_vagabond.pt").is_file()
    assert not (tmp_path / "best_marquise.pt").is_file()
    rows = [json.loads(line) for line in (tmp_path / "metrics.jsonl").read_text().splitlines()]
    assert len(rows[-1]["vs_tuber"]) == 1


def test_bc_share_and_mixed_opponents_sample_independent_seats():
    cfg = Config(
        factions=FOUR,
        envs=4,
        steps=16,
        hidden=16,
        league=1.0,
        tuber_opponent="mix",
        tuber_share=0.35,
        bc_share=0.35,
        mixed_opponents=True,
    )
    play = SelfPlay(cfg)
    model = make_policy(play.games[0], cfg.hidden)
    play.bc_model = make_policy(play.games[0], cfg.hidden).requires_grad_(False)
    play.snapshot(model)

    draws = [play._draw() for _ in range(600)]
    seat_names: list[str] = []
    tuber_levels: set[str] = set()
    heterogeneous = 0
    for seat, name, table in draws:
        assert name == "mixed" and isinstance(table, dict)
        assert set(table) == {f for f in range(4) if f != seat}
        names_at_table = [n for n, _ in table.values()]
        if len(set(names_at_table)) > 1:
            heterogeneous += 1
        for n, opp in table.values():
            seat_names.append(n)
            if n == "tuber":
                assert isinstance(opp, root_rs.TuberAi)
                tuber_levels.add(opp.level)

    assert 0.28 < seat_names.count("bc") / len(seat_names) < 0.42
    assert 0.28 < seat_names.count("tuber") / len(seat_names) < 0.42
    assert tuber_levels == {"hard", "medium", "easy"}
    assert heterogeneous > len(draws) * 0.5

    play.opponent = [play._draw() for _ in play.games]
    b = play.collect(model)
    assert len(b["action"]) == cfg.envs * cfg.steps


def test_kl_decay_iters_lr_floor_and_balanced_bc_tuber_eval(tmp_path):
    # Salva un checkpoint finto da usare come BC iniziale
    g0 = SelfPlay(Config(factions=FOUR, envs=1, steps=1, hidden=16)).games[0]
    bc_model = make_policy(g0, hidden=16)
    bc_path = tmp_path / "bc.pt"
    torch.save({"model": bc_model.state_dict(), "config": {"hidden": 16}}, bc_path)

    cfg = Config(
        factions=FOUR,
        envs=4,
        steps=16,
        iterations=3,
        eval_every=1,
        minibatches=2,
        epochs=1,
        hidden=16,
        eval_games=1,
        max_decisions=120,
        init_from=str(bc_path),
        critic_warmup=1,
        kl_coef=0.1,
        kl_decay_iters=1,
        lr_min_frac=0.2,
        bc_opponent=True,
        bc_share=0.35,
        tuber_opponent="mix",
        tuber_share=0.35,
        mixed_opponents=True,
    )
    out = tmp_path / "run"
    train(cfg, out)
    rows = [json.loads(line) for line in (out / "metrics.jsonl").read_text().splitlines()]
    assert len(rows) == 3
    # it 1 = critic_warmup (nessun kl_ref), it 2 = kl attivo, it 3 = kl decaduto a 0 (kl_decay_iters=1)
    assert "kl_ref" not in rows[0]
    assert "kl_ref" in rows[1] and rows[1]["kl_ref"] >= 0.0
    assert "kl_ref" not in rows[2]
    assert all(len(r["vs_tuber"]) == 4 and len(r["vs_bc"]) == 4 for r in rows)
    best_it = torch.load(out / "best.pt", weights_only=True)["iteration"]
    scores = [0.5 * np.mean(r["vs_tuber"]) + 0.5 * np.mean(r["vs_bc"]) for r in rows]
    assert best_it == 1 + int(np.argmax(scores))
    _, loaded_cfg = load(out / "latest.pt")
    assert loaded_cfg == cfg


def test_random_vagabond_character_covers_all_nine_in_selfplay_and_eval():
    # Law 9.3.1 / ADSET: con `random_vagabond_character` il personaggio è assegnato in setup,
    # evitando il collasso della policy su un solo personaggio (es. Arbiter).
    cfg = Config(
        factions=FOUR,
        train_factions="vagabond",
        random_vagabond_character=True,
        envs=9,
        steps=40,
        hidden=16,
        max_decisions=200,
        league=1.0,
    )
    play = SelfPlay(cfg)
    model = make_policy(play.games[0], cfg.hidden)
    char_ids = {i for i, n in enumerate(play.games[0].action_names) if n.startswith("character:")}
    assert len(char_ids) == 9

    b = play.collect(model)
    # Nessuna transizione del learner deve essere una scelta del personaggio
    assert not set(b["action"].tolist()) & char_ids

    # Su molte estrazioni uniformi compaiono tutti e 9 i personaggi
    drawn = {play._draw_vagabond_character() for _ in range(300)}
    assert len(drawn) == 9

    # In valutazione con 9 partite ogni personaggio viene provato esattamente una volta
    char_rates: dict[str, float] = {}
    rates = evaluate(
        model,
        cfg,
        games=9,
        eval_factions=[FACTIONS.index("vagabond")],
        char_rates_out=char_rates,
    )
    assert len(rates) == 1
    assert len(char_rates) == 9
    assert np.isclose(rates[0], float(np.mean(list(char_rates.values()))))


def test_vagabond_char_pfsp_prioritizes_weaker_characters():
    cfg = Config(
        factions=FOUR,
        train_factions="vagabond",
        random_vagabond_character=True,
        vagabond_char_pfsp=True,
        envs=2,
        steps=8,
        hidden=16,
        seed=42,
    )
    play = SelfPlay(cfg)
    names = [n.split(":")[1] for n in play.games[0].action_names if n.startswith("character:")]
    arb = names.index("Arbiter")
    vag = names.index("Vagrant")
    play.char_rate = [0.5] * len(names)
    play.char_rate[arb] = 0.95
    play.char_rate[vag] = 0.05

    counts = np.bincount([play._draw_vagabond_character() for _ in range(3000)], minlength=len(names))
    assert counts[vag] > counts[arb] * 2.0
    # Anche il personaggio più forte mantiene la quota minima (pavimento)
    assert counts[arb] / 3000 > 0.03


def test_train_logs_per_character_vagabond_rates(tmp_path):
    cfg = Config(
        factions=FOUR,
        train_factions="vagabond",
        random_vagabond_character=True,
        vagabond_char_pfsp=True,
        envs=4,
        steps=24,
        iterations=2,
        eval_every=2,
        minibatches=2,
        epochs=1,
        hidden=16,
        eval_games=9,
        max_decisions=120,
        tuber_opponent="mix",
        tuber_share=0.5,
        mixed_opponents=True,
    )
    train(cfg, tmp_path)
    rows = [json.loads(line) for line in (tmp_path / "metrics.jsonl").read_text().splitlines()]
    assert "vs_tuber_vag_chars" in rows[-1]
    assert len(rows[-1]["vs_tuber_vag_chars"]) == 9
    _, loaded_cfg = load(tmp_path / "latest.pt")
    assert loaded_cfg == cfg


def test_recorded_games_replay_with_the_assigned_vagabond_character():
    # Law 9.3.1: il personaggio assegnato da `random_vagabond_character` è un'azione della partita
    # come le altre. Il record la tiene dove è stata applicata, e non come scelta del learner, così
    # la partita si rigioca uguale (tools/training/net_viewer.py), anche col learner Vagabondo
    cfg = Config(factions=FOUR, envs=1, steps=1, hidden=16, max_decisions=150, record_games=1,
                 random_vagabond_character=True)
    recorded: list[dict] = []
    evaluate(make_policy(SelfPlay(cfg).games[0], cfg.hidden), cfg, games=1, record=recorded)
    assert sorted(g["factions"][g["learner_seat"]] for g in recorded) == sorted(FOUR.split(","))
    map_json = (DATA / "maps" / f"{cfg.map_name}.json").read_text()
    cards_json = (DATA / "cards" / "base.json").read_text()
    for game in recorded:
        g = new_game(map_json, cards_json, game["seed"], game["random_suits"],
                     [FACTIONS.index(f) for f in game["factions"]])
        names = g.action_names
        assigned = []
        for s in game["steps"]:
            if names[s["action"]].startswith("character:"):
                assigned.append(s["learner"])
            g.step(s["action"])
            g.resolve_chances()
        assert assigned == [False]
        assert g.winner == game["winner"] and g.winners == game["winners"]
        assert [g.vp(p) for p in range(g.num_players)] == game["vp"]


def test_policy_v2_never_samples_masked_action():
    from rl.ppo import PolicyV2, make_model

    for map_name in ("fall", "winter", "lake", "mountain"):
        cfg = Config(map_name=map_name, arch="v2", gnn_rounds=4, hidden=16, envs=1, steps=1)
        g = SelfPlay(cfg).games[0]
        model = make_model(g, cfg)
        assert isinstance(model, PolicyV2)
        clearings, global_ = g.observe(g.decider)
        mask = g.action_mask()
        logits, value = model(
            torch.as_tensor(clearings)[None],
            torch.as_tensor(global_)[None],
            torch.as_tensor(mask)[None].bool(),
            torch.as_tensor(g.adjacency())[None],
        )
        assert torch.isfinite(value).all()
        samples = torch.distributions.Categorical(logits=logits).sample((500,)).flatten().numpy()
        assert mask[samples].all(), f"azione mascherata campionata su {map_name}"


def test_policy_v2_padding_nodes_stay_zero_and_masked_pool_exact():
    from rl.ppo import make_model

    # Su Autunno ci sono 12 radure + 7 foreste = 19 nodi validi e 3 nodi padding a 0
    cfg = Config(map_name="fall", arch="v2", gnn_rounds=4, hidden=16, envs=1, steps=1)
    g = SelfPlay(cfg).games[0]
    model = make_model(g, cfg)
    c, gl = g.observe(g.decider)
    c_t = torch.as_tensor(c)[None]
    g_t = torch.as_tensor(gl)[None]
    m_t = torch.as_tensor(g.action_mask())[None].bool()
    a_t = torch.as_tensor(g.adjacency())[None]

    # Randomizza FiLM così beta/bias non sono nulli e verifichiamo che il re-masking tenga 0 il padding
    torch.manual_seed(7)
    for film in model.film:
        torch.nn.init.normal_(film.weight, std=0.5)
        torch.nn.init.normal_(film.bias, std=0.5)

    with torch.no_grad():
        h_final, valid, h_mean, h_max, _, trace = model.encode_nodes(c_t, g_t, a_t, return_trace=True)
        assert int(valid.sum()) == 19
        assert len(trace) == cfg.gnn_rounds + 1  # dopo embed + dopo ciascun blocco GNN
        for h_step in trace:
            assert torch.equal(h_step[:, ~valid[0]], torch.zeros_like(h_step[:, ~valid[0]]))
        h_valid = h_final[0, valid[0]]
        assert torch.allclose(h_mean[0], h_valid.mean(0), atol=1e-6)
        assert torch.allclose(h_max[0], h_valid.amax(0), atol=1e-6)

        # Guardia riga tutta a zero: h_max vale 0.0 (non -1e9) e nessun NaN in logits/value
        z_c = torch.zeros_like(c_t)
        _, z_valid, z_mean, z_max, _ = model.encode_nodes(z_c, g_t, a_t)
        assert not z_valid.any()
        assert torch.equal(z_mean, torch.zeros_like(z_mean))
        assert torch.equal(z_max, torch.zeros_like(z_max))
        logits, val = model(z_c, g_t, m_t, a_t)
        assert not torch.isnan(logits).any() and torch.isfinite(val).all()


def test_policy_v2_film_init_and_global_conditioning():
    from rl.ppo import make_model

    cfg = Config(map_name="fall", arch="v2", gnn_rounds=4, hidden=16, envs=1, steps=1)
    g = SelfPlay(cfg).games[0]
    c, gl = g.observe(g.decider)
    c_t = torch.as_tensor(c)[None]
    g_a = torch.as_tensor(gl)[None]
    g_b = torch.as_tensor(np.random.default_rng(123).random(gl.shape, np.float32))[None]
    m_all = torch.ones(1, g.action_space_size, dtype=torch.bool)
    a_t = torch.as_tensor(g.adjacency())[None]

    # (a) A init identità (film_r weight=0, bias=0), gli embedding dei nodi h non dipendono da global_
    torch.manual_seed(0)
    model = make_model(g, cfg)
    with torch.no_grad():
        h_a, *_ = model.encode_nodes(c_t, g_a, a_t)
        h_b, *_ = model.encode_nodes(c_t, g_b, a_t)
    assert torch.equal(h_a, h_b)

    # Un passo di ottimizzazione produce gradienti non nulli su film_r (nessuna trappola di simmetria)
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    logits, val = model(c_t, g_a, m_all, a_t)
    loss = val.pow(2).mean() + logits[:, :10].pow(2).mean()
    opt.zero_grad()
    loss.backward()
    assert any(film.weight.grad is not None and film.weight.grad.abs().max() > 0 for film in model.film)
    opt.step()

    # (b) Dopo l'aggiornamento (e con FiLM non nullo), sia h sia l'ordine relativo di clearing_logit dipendono da global_
    c0, n = root_rs.Game.CLEARING_ACTIONS, root_rs.Game.MAX_NODES
    with torch.no_grad():
        h_a2, *_ = model.encode_nodes(c_t, g_a, a_t)
        h_b2, *_ = model.encode_nodes(c_t, g_b, a_t)
        assert float((h_a2 - h_b2).abs().max()) > 1e-6
        la, _ = model(c_t, g_a, m_all, a_t)
        lb, _ = model(c_t, g_b, m_all, a_t)
        pa = la[0, c0:c0 + n] - la[0, c0:c0 + n].mean()
        pb = lb[0, c0:c0 + n] - lb[0, c0:c0 + n].mean()
        assert float((pa - pb).abs().max()) > 1e-6


def test_policy_v2_respects_dynamic_adjacency():
    # Law M.4.3: apertura di un sentiero chiuso su Montagna nel canale 0 cambia logits e value
    from rl.ppo import make_model

    torch.manual_seed(3)
    cfg = Config(map_name="mountain", arch="v2", gnn_rounds=4, hidden=16, envs=1, steps=1)
    g = SelfPlay(cfg).games[0]
    model = make_model(g, cfg)
    c, gl = g.observe(g.decider)
    c_t = torch.as_tensor(c)[None]
    g_t = torch.as_tensor(gl)[None]
    m_all = torch.ones(1, g.action_space_size, dtype=torch.bool)
    adj_a = torch.as_tensor(g.adjacency())[None]
    assert adj_a.shape == (1, 4, root_rs.Game.MAX_NODES, root_rs.Game.MAX_NODES)
    adj_b = adj_a.clone()
    # Trova due radure reali (0..12) non adiacenti e aggiungi un arco simmetrico nel canale 0
    found = False
    for u in range(12):
        for v in range(u + 1, 12):
            if adj_b[0, 0, u, v] == 0.0:
                adj_b[0, 0, u, v] = 1.0
                adj_b[0, 0, v, u] = 1.0
                found = True
                break
        if found:
            break
    assert found
    with torch.no_grad():
        la, va = model(c_t, g_t, m_all, adj_a)
        lb, vb = model(c_t, g_t, m_all, adj_b)
    assert float((la - lb).abs().max()) > 1e-6
    assert float((va - vb).abs().max()) > 1e-6


def test_policy_v2_four_channels_mandatory_adj_and_no_default_adj():
    import pytest
    from rl.ppo import V2_EDGE_CHANNELS, make_model

    assert root_rs.Game.EDGE_CHANNELS == 4
    assert V2_EDGE_CHANNELS == 4
    cfg = Config(map_name="fall", arch="v2", gnn_rounds=4, hidden=16, envs=1, steps=1)
    g = SelfPlay(cfg).games[0]
    model = make_model(g, cfg)
    assert not hasattr(model, "default_adj")
    sd = model.state_dict()
    assert "default_adj" not in sd
    for r in range(cfg.gnn_rounds):
        for ch in range(4):
            assert f"near.{r}.{ch}.weight" in sd
        assert torch.equal(sd[f"near.{r}.2.weight"], torch.zeros_like(sd[f"near.{r}.2.weight"]))
        assert torch.equal(sd[f"near.{r}.3.weight"], torch.zeros_like(sd[f"near.{r}.3.weight"]))

    c, gl = g.observe(g.decider)
    c_t = torch.as_tensor(c)[None]
    g_t = torch.as_tensor(gl)[None]
    m_t = torch.as_tensor(g.action_mask())[None].bool()
    adj4 = torch.as_tensor(g.adjacency())[None]
    # Fase 4: `adj` è obbligatorio sia su PolicyV2 sia su Policy v1
    with pytest.raises(TypeError):
        model(c_t, g_t, m_t)  # type: ignore[call-arg]
    m_v1 = make_policy(g, hidden=16)
    assert not hasattr(m_v1, "adj") and "adj" not in m_v1.state_dict()
    with pytest.raises(TypeError):
        m_v1(c_t, g_t, m_t)  # type: ignore[call-arg]

    # PolicyV2 rifiuta adj con solo 2 canali; accetta 4 canali
    with torch.no_grad():
        lo, va = model(c_t, g_t, m_t, adj4)
    assert torch.isfinite(va).all() and lo.shape == m_t.shape
    with pytest.raises((AssertionError, ValueError)):
        model(c_t, g_t, m_t, adj4[:, :2])

    # Policy v1 accetta 4 canali (legge i primi 2) e risponde all'adiacenza per campione (Law M.4.3)
    opened = adj4.clone()
    opened[0, 0, 0, 5] = opened[0, 0, 5, 0] = 1.0
    with torch.no_grad():
        l1, _ = m_v1(
            c_t.expand(2, -1, -1), g_t.expand(2, -1),
            torch.ones(2, g.action_space_size, dtype=torch.bool),
            torch.cat([adj4, opened], dim=0),
        )
    c0, n = root_rs.Game.CLEARING_ACTIONS, root_rs.Game.MAX_NODES
    assert not torch.allclose(l1[0, c0:c0 + n], l1[1, c0:c0 + n])


def test_policy_v2_rejects_faction_heads_and_nets():
    import pytest
    from rl.ppo import make_model

    g = SelfPlay(Config(envs=1, steps=1, hidden=16)).games[0]
    with pytest.raises(AssertionError):
        make_model(g, Config(arch="v2", gnn_rounds=4, hidden=16, faction_heads=True))
    with pytest.raises(AssertionError):
        make_model(g, Config(arch="v2", gnn_rounds=4, hidden=16, faction_nets=True))


def test_policy_v2_checkpoint_roundtrip_and_v1_compat(tmp_path):
    from rl.ppo import Policy, PolicyV2, make_model

    cfg_v2 = Config(arch="v2", gnn_rounds=4, hidden=16, envs=1, steps=1)
    g = SelfPlay(cfg_v2).games[0]
    m_v2 = make_model(g, cfg_v2)
    p_v2 = tmp_path / "v2.pt"
    from dataclasses import asdict
    torch.save({"model": m_v2.state_dict(), "config": asdict(cfg_v2), "iteration": 1}, p_v2)
    loaded_v2, lcfg_v2 = load(p_v2)
    assert isinstance(loaded_v2, PolicyV2)
    assert lcfg_v2.arch == "v2" and lcfg_v2.gnn_rounds == 4
    c, gl = g.observe(g.decider)
    c_t, g_t, m_t = torch.as_tensor(c)[None], torch.as_tensor(gl)[None], torch.as_tensor(g.action_mask())[None].bool()
    a_t = torch.as_tensor(g.adjacency())[None]
    with torch.no_grad():
        assert torch.equal(m_v2(c_t, g_t, m_t, a_t)[0], loaded_v2(c_t, g_t, m_t, a_t)[0])

    # Vecchio checkpoint v1 senza `arch`/`gnn_rounds` E con il vecchio buffer `adj` (2 canali)
    m_v1 = make_policy(g, hidden=16)
    p_v1 = tmp_path / "v1_legacy.pt"
    legacy_cfg = {k: v for k, v in asdict(Config(hidden=16)).items() if k not in ("arch", "gnn_rounds")}
    legacy_sd = {**m_v1.state_dict(), "adj": torch.zeros(2, root_rs.Game.MAX_NODES, root_rs.Game.MAX_NODES)}
    torch.save({"model": legacy_sd, "config": legacy_cfg, "iteration": 1}, p_v1)
    loaded_v1, lcfg_v1 = load(p_v1)
    assert isinstance(loaded_v1, Policy)
    assert lcfg_v1.arch == "v1" and lcfg_v1.gnn_rounds == 2
    with torch.no_grad():
        assert torch.equal(m_v1(c_t, g_t, m_t, a_t)[0], loaded_v1(c_t, g_t, m_t, a_t)[0])


def test_policy_v2_trains_one_ppo_iteration_with_critic_warmup(tmp_path):
    cfg = Config(
        factions=FOUR,
        arch="v2",
        gnn_rounds=4,
        hidden=32,
        random_vagabond_character=True,
        envs=2,
        steps=16,
        iterations=2,
        critic_warmup=1,
        epochs=1,
        minibatches=2,
        eval_every=2,
        eval_games=1,
        record_games=0,
        max_decisions=120,
    )
    play = SelfPlay(cfg)
    from rl.ppo import make_model
    m = make_model(play.games[0], cfg)
    b = play.collect(m)
    assert "adj_table" in b and "adj_index" in b
    sc, sg, sm = (torch.as_tensor(b[k][:4]) for k in ("clearings", "global", "mask"))
    sa = torch.as_tensor(b["adj_table"][b["adj_index"][:4]])
    with torch.no_grad():
        lb, vb = m(sc, sg, sm, sa)
    update(m, torch.optim.Adam(m.parameters(), lr=1e-2), b, cfg, value_only=True)
    with torch.no_grad():
        la, va = m(sc, sg, sm, sa)
    assert torch.equal(lb, la) and not torch.equal(vb, va)

    train(cfg, tmp_path)
    assert (tmp_path / "latest.pt").is_file()
    _, loaded_cfg = load(tmp_path / "latest.pt")
    assert loaded_cfg == cfg


def test_resolve_update_device_priority_and_validation(monkeypatch):
    import pytest
    from rl.ppo import resolve_update_device

    assert Config().update_device == "cpu"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    assert resolve_update_device("cpu").type == "cpu"
    assert resolve_update_device("auto").type == "cuda"

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert resolve_update_device("auto").type == "mps"

    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    assert resolve_update_device("auto").type == "cpu"

    for bad in ("mps", "cuda", "tpu", ""):
        with pytest.raises(ValueError):
            resolve_update_device(bad)


def test_train_update_device_auto_keeps_cpu_boundary_and_persistent_adam(monkeypatch, tmp_path):
    from dataclasses import asdict
    import rl.ppo as ppo_mod
    from rl.ppo import make_model, resolve_update_device

    expected_dev = resolve_update_device("auto")
    orig_snapshot = SelfPlay.snapshot
    orig_evaluate = ppo_mod.evaluate
    orig_update = ppo_mod.update
    for arch, rounds in (("v1", 2), ("v2", 4)):
        run_dir = tmp_path / arch
        init_path = tmp_path / f"{arch}_init.pt"
        base_cfg = Config(
            factions=FOUR,
            arch=arch,
            gnn_rounds=rounds,
            hidden=16,
            envs=2,
            steps=8,
            max_decisions=120,
        )
        g0 = SelfPlay(base_cfg).games[0]
        init_m = make_model(g0, base_cfg)
        init_sd = {k: v.clone() for k, v in init_m.state_dict().items()}
        torch.save({"model": init_sd, "config": asdict(base_cfg), "iteration": 0}, init_path)

        snap_devices: list[str] = []
        eval_devices: list[str] = []
        upd_calls: list[tuple[str, str | None, list[str]]] = []

        def spy_snapshot(self, model):
            snap_devices.extend(p.device.type for p in model.parameters())
            snap_devices.extend(b.device.type for b in model.buffers())
            assert self.bc_model is not None
            assert all(p.device.type == "cpu" for p in self.bc_model.parameters())
            return orig_snapshot(self, model)

        def spy_evaluate(model, *args, **kwargs):
            eval_devices.extend(p.device.type for p in model.parameters())
            eval_devices.extend(b.device.type for b in model.buffers())
            return orig_evaluate(model, *args, **kwargs)

        def spy_update(model, opt, b, cfg, ref=None, kl_coef=0.0, value_only=False):
            m_dev = next(model.parameters()).device.type
            r_dev = next(ref.parameters()).device.type if ref is not None else None
            # Adam tiene lo scalare `step` su CPU di default; i momenti (`exp_avg`, `exp_avg_sq`)
            # devono restare sul device di update fra un'iterazione e la successiva.
            st_devs = [
                v.device.type
                for st in opt.state.values()
                for k, v in st.items()
                if k in ("exp_avg", "exp_avg_sq") and isinstance(v, torch.Tensor)
            ]
            upd_calls.append((m_dev, r_dev, st_devs))
            return orig_update(model, opt, b, cfg, ref=ref, kl_coef=kl_coef, value_only=value_only)

        monkeypatch.setattr(SelfPlay, "snapshot", spy_snapshot)
        monkeypatch.setattr(ppo_mod, "evaluate", spy_evaluate)
        monkeypatch.setattr(ppo_mod, "update", spy_update)

        cfg = Config(
            factions=FOUR,
            arch=arch,
            gnn_rounds=rounds,
            hidden=16,
            init_from=str(init_path),
            bc_opponent=True,
            kl_coef=0.02,
            critic_warmup=1,
            update_device="auto",
            envs=2,
            steps=8,
            iterations=2,
            epochs=1,
            minibatches=2,
            snapshot_every=2,
            save_every=2,
            eval_every=2,
            eval_games=1,
            record_games=0,
            max_decisions=120,
            lr=1e-2,
        )
        returned = train(cfg, run_dir)
        # Il modello restituito, gli snapshot e la valutazione restano sempre su CPU
        assert all(p.device.type == "cpu" for p in returned.parameters())
        assert all(b.device.type == "cpu" for b in returned.buffers())
        assert snap_devices and set(snap_devices) == {"cpu"}
        assert eval_devices and set(eval_devices) == {"cpu"}
        # I pesi della copia CPU sono stati aggiornati e sincronizzati dal device di update
        assert any(not torch.equal(init_sd[k], v) for k, v in returned.state_dict().items())
        # Modello di training, ancora KL e stato Adam restano sul device target tra iterazioni
        assert len(upd_calls) == 2
        assert upd_calls[0][0] == expected_dev.type and upd_calls[1][0] == expected_dev.type
        assert upd_calls[0][1] == expected_dev.type and upd_calls[1][1] == expected_dev.type
        assert upd_calls[1][2] and set(upd_calls[1][2]) == {expected_dev.type}
        # I checkpoint salvati contengono solo tensori CPU (anche caricando senza map_location)
        for ckpt_name in ("latest.pt", "best.pt", "it00002.pt"):
            raw = torch.load(run_dir / ckpt_name, weights_only=True)
            assert all(t.device.type == "cpu" for t in raw["model"].values())
        loaded_m, loaded_cfg = load(run_dir / "latest.pt")
        assert all(p.device.type == "cpu" for p in loaded_m.parameters())
        assert loaded_cfg.update_device == "auto"

    # Policy multi-testa su device target (verifica `rows` sullo stesso device di `z`)
    g_h = SelfPlay(Config(factions=FOUR, envs=1, steps=1, hidden=16)).games[0]
    m_heads = make_policy(g_h, hidden=16, heads=4).to(expected_dev)
    c, gl = g_h.observe(g_h.decider)
    c_t = torch.as_tensor(c, device=expected_dev)[None]
    g_t = torch.as_tensor(gl, device=expected_dev)[None]
    m_t = torch.as_tensor(g_h.action_mask(), device=expected_dev)[None].bool()
    a_t = torch.as_tensor(g_h.adjacency(), device=expected_dev)[None]
    with torch.no_grad():
        lo, va = m_heads(c_t, g_t, m_t, a_t)
    assert lo.device.type == expected_dev.type and va.device.type == expected_dev.type


def test_active_maps_parsing_and_validation():
    import pytest
    from rl.ppo import active_maps

    assert active_maps(Config()) == ["fall"]
    assert active_maps(Config(map_name="lake")) == ["lake"]
    assert active_maps(Config(maps="fall,winter,lake,mountain")) == ["fall", "winter", "lake", "mountain"]
    assert active_maps(Config(maps=" fall , lake , fall ")) == ["fall", "lake"]
    with pytest.raises(ValueError):
        active_maps(Config(maps="fall,atlantis"))


def test_multimap_selfplay_balanced_maps_and_fall_only_bc_share():
    from collections import Counter
    from rl.ppo import make_model

    cfg = Config(
        factions=FOUR,
        arch="v2",
        gnn_rounds=4,
        hidden=16,
        maps="fall,winter,lake,mountain",
        random_suits=True,
        random_vagabond_character=True,
        envs=16,
        steps=4,
        league=1.0,
        bc_share=0.5,
        bc_opponent=True,
        tuber_opponent="easy",
        tuber_share=0.3,
        mixed_opponents=True,
        seed=42,
    )
    play = SelfPlay(cfg)
    assert Counter(play.game_map) == {"fall": 4, "winter": 4, "lake": 4, "mountain": 4}

    bc_m = make_policy(play.games[0], hidden=16).eval()
    play.bc_model = bc_m
    play.fixed["bc"] = bc_m  # type: ignore[assignment]
    play.rate["bc"] = [0.25] * 4

    seen_by_map: dict[str, Counter[str]] = {m: Counter() for m in ("fall", "winter", "lake", "mountain")}
    for m in seen_by_map:
        for _ in range(150):
            draw = play._draw(m)
            assert draw is not None and isinstance(draw[2], dict)
            for nm, _ in draw[2].values():
                seen_by_map[m][nm] += 1

    # BC-v2 è fuori dominio fuori da Autunno: deve apparire solo su "fall", mai sulle altre 3 mappe
    assert seen_by_map["fall"]["bc"] > 100
    for other in ("winter", "lake", "mountain"):
        assert seen_by_map[other]["bc"] == 0
        assert seen_by_map[other]["tuber"] > 100

    # Caso limite bc_share + tuber_share == 1.0: fuori da Autunno rinormalizza al 100% su tuber
    cfg_full = Config(
        factions=FOUR, maps="fall,winter", envs=2, steps=2, league=1.0,
        bc_share=0.4, tuber_opponent="easy", tuber_share=0.6, mixed_opponents=True, seed=0,
    )
    play_full = SelfPlay(cfg_full)
    play_full.bc_model = bc_m
    for _ in range(40):
        draw = play_full._draw("winter")
        assert draw is not None and all(nm == "tuber" for nm, _ in draw[2].values())

    # collect() su 4 mappe popola `adj_table` con tutte e 4 le topologie (inclusi ch2 Montagna e ch3 Lago)
    cfg_col = Config(
        factions=FOUR, arch="v2", gnn_rounds=4, hidden=16,
        maps="fall,winter,lake,mountain", envs=4, steps=4, league=0.0,
        epochs=1, minibatches=2, max_decisions=60, seed=1,
    )
    play_col = SelfPlay(cfg_col)
    m_v2 = make_model(play_col.games[0], cfg_col)
    b = play_col.collect(m_v2)
    assert len(b["adj_table"]) >= 4
    # Almeno una matrice ha sentieri chiusi (ch2, Montagna) e almeno una ha il lago (ch3, Lago)
    assert float(b["adj_table"][:, 2].sum()) > 0.0
    assert float(b["adj_table"][:, 3].sum()) > 0.0
    update(m_v2, torch.optim.Adam(m_v2.parameters(), lr=1e-3), b, cfg_col)


def test_multimap_train_and_per_map_evaluation(tmp_path):
    from dataclasses import asdict

    bc_cfg = Config(factions=FOUR, hidden=16, envs=1, steps=1)
    bc_path = tmp_path / "bc.pt"
    bc_m = make_policy(SelfPlay(bc_cfg).games[0], hidden=16)
    torch.save({"model": bc_m.state_dict(), "config": asdict(bc_cfg), "iteration": 1}, bc_path)

    run_dir = tmp_path / "mm_run"
    cfg = Config(
        factions=FOUR,
        arch="v2",
        gnn_rounds=4,
        hidden=16,
        maps="fall,winter,lake,mountain",
        random_suits=True,
        random_vagabond_character=True,
        bc_checkpoint=str(bc_path),
        bc_share=0.4,
        tuber_opponent="easy",
        tuber_share=0.35,
        mixed_opponents=True,
        league=0.75,
        envs=4,
        steps=8,
        iterations=1,
        epochs=1,
        minibatches=2,
        eval_every=1,
        eval_games=1,
        record_games=0,
        max_decisions=50,
        update_device="auto",
        seed=0,
    )
    train(cfg, run_dir)
    rows = [json.loads(line) for line in (run_dir / "metrics.jsonl").read_text().splitlines()]
    assert len(rows) == 1
    row = rows[0]
    expected_maps = {"fall", "winter", "lake", "mountain"}
    assert set(row["vs_greedy_by_map"].keys()) == expected_maps
    assert set(row["vs_tuber_by_map"].keys()) == expected_maps
    assert "vs_bc" in row and len(row["vs_bc"]) == 4
    _, loaded_cfg = load(run_dir / "latest.pt")
    assert loaded_cfg.maps == "fall,winter,lake,mountain"


TEN = ",".join(ALL_FACTIONS)


def test_tables_have_the_recommended_reach():
    # Law 5.2: somma minima di Portata 21 in quattro e 25 in cinque; Law 5: niente tavoli con cinque
    # fazioni che partono da un angolo, vogliono l'Advanced Setup
    four, five = tables(Config(factions=TEN, players="4,5"))
    assert (len(four), len(five)) == (163, 220)
    for group, n, least in ((four, 4, 21), (five, 5, 25)):
        assert all(len(set(t)) == n and sum(REACH[f] for f in t) >= least == MIN_REACH[n] for t in group)
        assert {f for t in group for f in t} == set(range(len(ALL_FACTIONS)))
    # il motore li apre tutti, e rifiuta proprio quelli esclusi per gli angoli
    fall, cards = ((DATA / name).read_text() for name in ("maps/fall.json", "cards/base.json"))
    for table in four + five:
        new_game(fall, cards, 0, order=table)
    enough = [t for t in itertools.combinations(range(10), 5) if sum(REACH[f] for f in t) >= 25 and t not in five]
    assert len(enough) == 6
    for table in enough:
        with pytest.raises(ValueError, match="InvalidConfig"):
            new_game(fall, cards, 0, order=table)
    # senza `players` giocano sempre tutte le fazioni scelte, qualunque sia la somma
    assert tables(Config()) == [[(0, 1, 2, 3)]]
    assert tables(Config(factions="alliance,lizard")) == [[(2, 4)]]
    with pytest.raises(ValueError, match="nessun tavolo da 3"):
        tables(Config(factions="alliance,lizard,corvid", players="3"))


def test_every_game_draws_its_own_table():
    cfg = Config(factions=TEN, players="4,5", envs=120, steps=1, hidden=16)
    play = SelfPlay(cfg)
    valid = {t for group in tables(cfg) for t in group}
    assert all(tuple(sorted(o)) in valid and g.num_players == len(o) for g, o in zip(play.games, play.order))
    sizes = [len(o) for o in play.order]
    assert 40 < sizes.count(4) < 80  # metà e metà
    assert {f for o in play.order for f in o} == set(range(len(ALL_FACTIONS)))
    # il numero di giocatori non dipende dalla mappa, che gira a turno
    maps = SelfPlay(Config(factions=TEN, players="4,5", maps="fall,winter", envs=40, steps=1, hidden=16))
    assert {(m, len(o)) for m, o in zip(maps.game_map, maps.order)} == {(m, n) for m in ("fall", "winter") for n in (4, 5)}
    # il learner si siede solo a fazioni presenti, gli avversari a tutte le altre
    league = SelfPlay(Config(factions=TEN, players="4,5", envs=60, steps=1, hidden=16, league=1.0, mixed_opponents=True))
    for (seat, _, others), order in zip(league.opponent, league.order):
        assert {seat, *others} == set(order) and seat not in others
    # un allenamento su una fazione sola la vuole a ogni tavolo
    only = SelfPlay(Config(factions=TEN, players="4,5", train_factions="lizard", envs=30, steps=1, hidden=16))
    assert all(o[0] == ALL_FACTIONS.index("lizard") for o in only.opponent)


def test_chains_with_tables_of_different_sizes():
    # partite troncate presto, così ogni posto della raccolta passa da tavoli da 4 e da 5
    cfg = Config(factions=TEN, players="4,5", envs=6, steps=1500, max_decisions=600, shaping=0.0, hidden=16, league=0.0)
    play = SelfPlay(cfg)
    b = play.collect(make_policy(play.games[0], cfg.hidden))
    assert {len(t) for *_, t in play.finished} == {4, 5}
    # una catena per giocatore di ogni partita, finita o ancora aperta
    seats = sum(len(t) for *_, t in play.finished) + sum(g.num_players for g in play.games)
    assert (b["next"] < 0).sum() == seats
    assert b["done"].sum() == sum(len(t) for w, _, _, t in play.finished if w is not None)
    # un giocatore non eredita la catena di chi sedeva allo stesso posto nella partita di prima
    faction = viewer_faction(torch.as_tensor(b["global"])).numpy()
    linked = np.flatnonzero(b["next"] >= 0)
    assert (faction[linked] == faction[b["next"][linked]]).all()


def test_a_finished_table_of_five_is_zero_sum():
    assert np.isclose(sum(outcome(p, [2], 5) for p in range(5)), 0) and outcome(0, [2], 5) == -1 / 4
    # avversari tutti casuali: il learner prende il premio del suo tavolo, da 4 o da 5
    cfg = Config(factions=TEN, players="4,5", envs=8, steps=700, shaping=0.0, hidden=16, league=1.0, fixed_share=1.0,
                 seed=1)
    play = SelfPlay(cfg)
    play.fixed = {"random": play.fixed["random"]}
    play.opponent = [play._draw(m, o) for m, o in zip(play.game_map, play.order)]
    b = play.collect(make_policy(play.games[0], cfg.hidden))
    ended = [(w, s, t) for w, _, s, t in play.finished if w is not None]
    assert {len(t) for *_, t in ended} == {4, 5}
    expected = sorted(1 / len(w) if s in w else -1 / (len(t) - len(w)) for w, s, t in ended)
    assert np.allclose(np.sort(b["reward"][b["done"]]), expected)


def test_the_scripted_ai_plays_only_the_base_factions():
    # `root-ai` conosce le quattro fazioni base: con le altre muoverebbe a caso
    cfg = Config(factions=TEN, players="4,5", envs=1, steps=1, hidden=16, league=1.0, mixed_opponents=True,
                 tuber_opponent="hard", tuber_share=0.5)
    play = SelfPlay(cfg)
    names: dict[bool, list[str]] = {True: [], False: []}
    for _ in range(400):
        order = play._draw_table()
        _, _, others = play._draw("fall", order)
        for f, (name, _) in others.items():
            names[f < len(FACTIONS)].append(name)
    assert "tuber" not in names[False]
    assert 0.4 < names[True].count("tuber") / len(names[True]) < 0.6
    # un avversario solo per tutti i posti: l'IA a regole va bene solo se gli altri sono tutti base
    cfg.mixed_opponents = False
    single = [play._draw("fall", (0, 1, 2, 9)) for _ in range(200)]
    assert {seat for seat, name, _ in single if name == "tuber"} == {9}


def test_forced_moves_are_played_but_not_learned():
    changes = dict(factions=TEN, players="4,5", envs=6, steps=400, max_decisions=700, hidden=16, seed=2)
    for league in (0.0, 1.0):  # in self-play tutti i posti sono del learner, in league uno solo
        done = []
        for skip in (False, True):
            torch.manual_seed(0)
            play = SelfPlay(Config(**changes, league=league, skip_forced=skip))
            b = play.collect(make_policy(play.games[0], 16))
            legal = b["mask"].sum(1)
            assert (legal == 1).any() != skip and (legal == 2).any()  # fra due mosse c'è già una scelta
            # le decisioni saltate contano nella durata della partita: con gli stessi dati si va più avanti
            done.append(sum(n for _, n, *_ in play.finished) + sum(play.lengths))
            # le catene restano intere, sempre della stessa fazione
            faction = viewer_faction(torch.as_tensor(b["global"])).numpy()
            linked = np.flatnonzero(b["next"] >= 0)
            assert (faction[linked] == faction[b["next"][linked]]).all() and (b["next"][linked] > linked).all()
        assert done[1] > done[0]


@pytest.mark.parametrize("seed", range(3))
def test_shaping_adds_up_across_skipped_moves(seed: int):
    # una partita intera senza sconto: le ricompense di ogni posto fanno esito meno potenziale iniziale
    torch.manual_seed(seed)
    cfg = Config(factions=TEN, players="4", envs=1, steps=2500, hidden=16, league=0.0, gamma=1.0, seed=seed, skip_forced=True)
    play = SelfPlay(cfg)
    b = play.collect(make_policy(play.games[0], 16))
    won, _, _, table = play.finished[0]
    assert won is not None
    faction = viewer_faction(torch.as_tensor(b["global"])).numpy()
    ends = np.flatnonzero(b["done"])[:4]
    assert {faction[end] for end in ends} == set(table) and (b["phi"][ends] != 0).any()
    for end in ends:
        chain = [end]
        while (before := np.flatnonzero(b["next"] == chain[-1])).size:
            chain.append(before[0])
        prize = 1 / len(won) if faction[end] in won else -1 / (4 - len(won))
        assert np.isclose(b["reward"][chain].sum(), prize - b["phi"][chain[-1]], atol=1e-5)


def test_the_ladder_gives_each_faction_the_tables_it_can_win_or_lose():
    cfg = Config(factions=TEN, players="4,5", envs=1, steps=1, hidden=16, league=1.0, tuber_opponent="hard",
                 tuber_share=0.5, fixed_share=0.0, ladder=True)
    play = SelfPlay(cfg)
    play.snapshot(make_policy(play.games[0], 16))
    keepers, riverfolk, marquise = (ALL_FACTIONS.index(f) for f in ("keepers", "riverfolk", "marquise"))
    # i Keepers vincono solo contro Random, i Riverfolk perdono solo in league, la Marchesa è alla pari con Greedy
    for kind, rates in (("all_random", (0.4, 1.0, 1.0)), ("all_greedy", (0.0, 1.0, 0.5)), ("league", (0.0, 0.5, 0.0))):
        for faction, rate in zip((keepers, riverfolk, marquise), rates):
            play.rate[kind][faction] = rate
    drawn: dict[int, list[str]] = {keepers: [], riverfolk: [], marquise: []}
    allowed = {"all_random": {"random"}, "all_greedy": {"greedy"}, "league": {"tuber", "snapshot1"}}
    for _ in range(1500):
        seat, kind, others = play._draw("fall", (marquise, riverfolk, keepers, 3))
        assert len(others) == 3 and seat not in others
        assert {name for name, _ in others.values()} <= allowed[kind]
        if seat in drawn:
            drawn[seat].append(kind)
    share = {seat: max(allowed, key=kinds.count) for seat, kinds in drawn.items()}
    assert share == {keepers: "all_random", riverfolk: "league", marquise: "all_greedy"}
    assert all(kinds.count(share[seat]) / len(kinds) > 0.8 for seat, kinds in drawn.items())


def test_the_result_counts_for_the_kind_of_table():
    cfg = Config(factions=TEN, players="4,5", envs=6, steps=300, max_decisions=200, hidden=16, league=1.0, ladder=True)
    play = SelfPlay(cfg)
    play.collect(make_policy(play.games[0], cfg.hidden))
    seats = {seat for _, _, seat, _ in play.finished}
    kinds = ("all_random", "all_greedy", "league")
    moved = {f for kind in kinds for f, rate in enumerate(play.rate[kind]) if rate != 0.5}
    assert moved == seats  # partite troncate: ogni posto del learner ha il suo risultato, gli altri no
    assert not set(kinds) & set(SelfPlay(Config(envs=1, steps=1)).rate)


def test_evaluation_tables_are_valid_and_rotate_the_seat():
    cfg = Config(factions=TEN, players="4,5", hidden=16, record_games=40, max_decisions=1)
    model = make_policy(SelfPlay(Config(envs=1, steps=1)).games[0], cfg.hidden)
    recorded: list[dict] = []
    lizard = ALL_FACTIONS.index("lizard")
    rates = evaluate(model, cfg, games=40, record=recorded, eval_factions=[0, lizard])
    valid = {t for group in tables(cfg) for t in group}
    assert np.allclose(rates, (1 / 4 + 1 / 5) / 2)  # tutte troncate: la quota è quella del tavolo
    for faction, games in ((0, recorded[:40]), (lizard, recorded[40:])):
        for game in games:
            order = [ALL_FACTIONS.index(f) for f in game["factions"]]
            assert tuple(sorted(order)) in valid and order[game["learner_seat"]] == faction
        seats = {(len(g["factions"]), g["learner_seat"]) for g in games}
        assert seats == {(n, s) for n in (4, 5) for s in range(n)}


def test_training_on_ten_factions_from_a_base_network(tmp_path):
    base_cfg = Config(hidden=16, arch="v2", gnn_rounds=2)
    base = make_model(SelfPlay(Config(envs=1, steps=1)).games[0], base_cfg)
    torch.save(checkpoint(base, base_cfg, 1), tmp_path / "base.pt")
    cfg = Config(factions=TEN, players="4,5", arch="v2", gnn_rounds=2, envs=4, steps=32, iterations=2, eval_every=1,
                 minibatches=2, hidden=16, eval_games=2, record_games=1, max_decisions=150, random_suits=True,
                 tuber_opponent="hard", mixed_opponents=True, faction_adv_norm=True, critic_warmup=1,
                 init_from=str(tmp_path / "base.pt"))
    train(cfg, tmp_path / "run")
    rows = [json.loads(line) for line in (tmp_path / "run" / "metrics.jsonl").read_text().splitlines()]
    # contro Greedy tutte e dieci ai tavoli misti; contro l'IA a regole le base al loro tavolo, come prima
    assert all(len(r["vs_greedy"]) == len(r["league_by_seat"]) == 10 and len(r["vs_tuber"]) == 4 for r in rows)
    best = torch.load(tmp_path / "run" / "best.pt", weights_only=True)["iteration"]
    assert best == 1 + int(np.argmax([np.mean(r["vs_greedy"]) for r in rows]))
    assert (tmp_path / "run" / "best_keepers.pt").is_file()
    # le partite registrate si rigiocano uguali
    map_json = (DATA / "maps" / "fall.json").read_text()
    cards_json = (DATA / "cards" / "base.json").read_text()
    games = [json.loads(f.read_text()) for f in sorted((tmp_path / "run" / "games").iterdir())]
    assert {f for game in games for f in game["factions"]} > set(FACTIONS)
    for game in games:
        g = new_game(map_json, cards_json, game["seed"], True, [ALL_FACTIONS.index(f) for f in game["factions"]])
        for step in game["steps"]:
            g.step(step["action"])
            g.resolve_chances()
        assert [g.vp(p) for p in range(g.num_players)] == game["vp"]
    loaded, loaded_cfg = load(tmp_path / "run" / "latest.pt")
    assert loaded_cfg == cfg


def test_separate_networks_refuse_the_expansions():
    # ne hanno una per fazione base: le altre righe resterebbero senza valori
    game = SelfPlay(Config(envs=1, steps=1)).games[0]
    for flag in ("faction_heads", "faction_nets"):
        with pytest.raises(AssertionError, match="solo le quattro fazioni base"):
            make_model(game, Config(factions=TEN, players="4", hidden=16, **{flag: True}))


def parallel_config(**changes) -> Config:
    return Config(**{**dict(factions=TEN, players="4,5", maps="fall,winter", arch="v2", gnn_rounds=1, hidden=16, envs=4,
                            steps=60, max_decisions=90, league=0.7, mixed_opponents=True, tuber_opponent="mix",
                            random_vagabond_character=True, vagabond_char_pfsp=True, workers=2), **changes})


def test_parallel_collection_is_the_union_of_what_each_worker_collects():
    cfg = parallel_config()
    play = ParallelPlay(cfg)
    alone = [SelfPlay(worker_config(cfg, k)) for k in range(cfg.workers)]
    # ogni processo ha il suo generatore: qui se ne tiene lo stato fra una raccolta e l'altra
    noise = [torch.Generator().manual_seed(worker_config(cfg, k).seed).get_state() for k in range(cfg.workers)]
    finished: list = []
    threads = torch.get_num_threads()
    # la seconda raccolta riparte dalle partite a metà, con pesi nuovi e la rete appena entrata nel pool
    for turn in range(2):
        model = make_model(play.games[0], cfg)
        if turn:
            play.snapshot(model)
        batches = []
        torch.set_num_threads(1)  # come nei processi
        try:
            for k, one in enumerate(alone):
                one.rate, one.char_rate = copy.deepcopy(play.rate), list(play.char_rate)
                if turn:
                    one.snapshots["snapshot1"] = model
                torch.set_rng_state(noise[k])
                batches.append(one.collect(model))
                noise[k] = torch.get_rng_state()
                finished += one.finished
                one.finished = []
        finally:
            torch.set_num_threads(threads)
        b = play.collect(model)
        assert len(b["action"]) == cfg.envs * cfg.steps
        start = 0
        for mine in batches:
            n = len(mine["action"])
            here = slice(start, start + n)
            for key in ("action", "done", "mask", "global", "clearings"):
                assert (b[key][here] == mine[key]).all(), key
            for key in ("logp", "value", "reward", "boot", "adv", "ret"):
                assert np.allclose(b[key][here], mine[key], atol=1e-5), key
            # gli indici puntano alle righe spostate, non a quelle di un altro processo
            assert (b["adj_table"][b["adj_index"][here]] == mine["adj_table"][mine["adj_index"]]).all()
            linked = mine["next"] >= 0
            assert (b["next"][here][linked] == mine["next"][linked] + start).all()
            assert (b["next"][here][~linked] == -1).all()
            start += n
        assert play.finished == finished != []
    assert any("snapshot1" in {name for name, _ in o[2].values()} for one in alone for o in one.opponent if o)


def test_workers_do_not_play_the_same_games():
    cfg = parallel_config()
    a, b = (SelfPlay(worker_config(cfg, k)) for k in range(2))
    assert len(a.games) + len(b.games) == cfg.envs
    assert not any((x.observe(0)[1] == y.observe(0)[1]).all() for x, y in zip(a.games, b.games))


def test_workers_share_the_pool_and_the_win_rates():
    cfg = parallel_config(pool_size=2, league=1.0, tuber_opponent="", fixed_share=0.5)
    play = ParallelPlay(cfg)
    model = make_model(play.games[0], cfg)
    for k in range(1, 5):
        play.collect(model)
        play.snapshot(model)
        # il pool resta limitato, e i processi rispondono sugli stessi avversari
        assert len(play.snapshots) == min(k, 2)
        assert set(play.rate) == {"random", "greedy", *play.snapshots}
    # partite tutte troncate: ogni risultato vale 1/4 o 1/5, quindi i win-rate scendono da 0,5 e restano sopra 1/5
    played = [r for name in ("random", "greedy") for r in play.rate[name] if r != 0.5]
    assert played and all(0.2 < r < 0.5 for r in played)
    assert play.finished and all(w is None for w, *_ in play.finished)


def test_overlapping_collections_come_from_the_weights_of_the_update_before():
    cfg = parallel_config(overlap=True)
    play = ParallelPlay(cfg)
    models = []
    for seed in range(3):
        torch.manual_seed(seed)
        models.append(make_model(play.games[0], cfg))
    batches = []
    for model in models:
        batches.append(play.collect(model))
        play.snapshot(model)

    def played_by(b: dict[str, np.ndarray], model: torch.nn.Module) -> bool:
        with torch.no_grad():
            logits, _ = model(*(torch.as_tensor(b[k]) for k in ("clearings", "global", "mask")),
                              torch.as_tensor(b["adj_table"][b["adj_index"]], dtype=torch.float32))
        logp = torch.log_softmax(logits, -1)[torch.arange(len(logits)), torch.as_tensor(b["action"])]
        return np.allclose(logp.numpy(), b["logp"], atol=1e-4)

    # la prima si aspetta, poi ognuna è cominciata mentre si aggiornava la rete di quella prima
    assert [[played_by(b, m) for m in models] for b in batches] == [
        [True, False, False], [True, False, False], [False, True, False]]
    # le partite vanno avanti senza ripetersi, e il pool resta quello di tutti
    assert not (batches[0]["global"] == batches[1]["global"]).all()
    play.collect(models[0])
    assert set(play.rate) - {"random", "greedy", "tuber"} == set(play.snapshots) == {"snapshot1", "snapshot2", "snapshot3"}


@pytest.mark.parametrize("overlap", (False, True))
def test_training_with_workers(tmp_path, overlap: bool):
    cfg = parallel_config(steps=32, iterations=3, eval_every=3, eval_games=1, minibatches=2, record_games=0,
                          snapshot_every=1, overlap=overlap)
    train(cfg, tmp_path)
    rows = [json.loads(line) for line in (tmp_path / "metrics.jsonl").read_text().splitlines()]
    assert len(rows) == 3 and rows[-1]["pool"] == 3 and all(np.isfinite(r["vf"]) for r in rows)
    assert load(tmp_path / "latest.pt")[1] == cfg


def test_a_lost_worker_stops_the_training():
    # meglio un errore subito che una notte con meno partite di quelle dichiarate
    cfg = parallel_config()
    play = ParallelPlay(cfg)
    model = make_model(play.games[0], cfg)
    play.processes[1].terminate()
    play.processes[1].join()
    with pytest.raises((EOFError, OSError)):
        play.collect(model)


def test_workers_refuse_what_they_would_not_do(tmp_path):
    with pytest.raises(ValueError, match="multiplo"):
        train(parallel_config(envs=5, iterations=1), tmp_path)
    with pytest.raises(ValueError, match="overlap"):  # da solo non farebbe niente
        train(Config(overlap=True, iterations=1), tmp_path)
    for opponent in (dict(bc_share=0.2), dict(bc_opponent=True), dict(extra_opponent="x.pt")):
        with pytest.raises(ValueError, match="avversari"):
            ParallelPlay(parallel_config(**opponent))
