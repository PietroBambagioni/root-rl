using HarmonyLib;
using Il2CppInterop.Runtime.InteropTypes.Arrays;
using tuber.client.menus;

namespace RootOracle;

// Salta l'introduzione all'avvio: TuberSplashBehaviour.Start() riproduce in sequenza le
// animazioni in introAnimations; svuotando l'array la coroutine termina subito.
[HarmonyPatch(typeof(TuberSplashBehaviour), "Start")]
internal static class SkipIntroPatch
{
    private static void Prefix(TuberSplashBehaviour __instance)
    {
        int n = __instance.introAnimations?.Length ?? 0;
        __instance.introAnimations = new Il2CppReferenceArray<tuber.client.animation.TuberTriggeredBlockingAnimation>(0);
        Plugin.Logger.LogInfo($"SkipIntro: {n} animazioni di apertura saltate");
    }
}
