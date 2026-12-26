import { onCleanup, onMount } from 'solid-js';
import { JunqiSceneController, RankCardInfo, SceneGameState } from '../scene/junqiSceneController';

export interface GameCanvasProps {
  liteMode?: boolean;
  onControllerReady?: (controller: JunqiSceneController) => void;
  onStateChange?: (state: SceneGameState) => void;
  onRankCard?: (info: RankCardInfo | null) => void;
  onToast?: (text: string, kind?: 'info' | 'draw') => void;
}

export default function GameCanvas(props: GameCanvasProps) {
  let containerRef: HTMLDivElement | undefined;
  let controller: JunqiSceneController | null = null;

  onMount(() => {
    if (!containerRef) return;
    const ctrl = new JunqiSceneController(containerRef, {
      liteMode: props.liteMode,
      onStateChange: (s) => props.onStateChange?.(s),
      onRankCard: (info) => props.onRankCard?.(info),
      onToast: (t, kind) => props.onToast?.(t, kind)
    });
    controller = ctrl;
    props.onControllerReady?.(ctrl);
    void ctrl.init();
  });

  onCleanup(() => {
    controller?.dispose();
    controller = null;
  });

  return (
    <div
      ref={containerRef}
      class="junqi-canvas-host"
      style="position:fixed;inset:0;z-index:1;width:100vw;height:100vh;overflow:hidden;touch-action:none;user-select:none;"
    />
  );
}
