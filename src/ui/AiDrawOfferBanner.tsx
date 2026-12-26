import { Show } from 'solid-js';
import { DifficultyTierId, getDifficultyTier } from '../core/aiDifficulty';

export interface AiDrawOfferBannerProps {
  visible: boolean;
  difficultyTier: DifficultyTierId;
  onAccept: () => void;
  onDecline: () => void;
}

export default function AiDrawOfferBanner(props: AiDrawOfferBannerProps) {
  return (
    <Show when={props.visible}>
      <div
        style="position:fixed;z-index:36;left:50%;top:46%;transform:translate(-50%,-50%);min-width:270px;max-width:90vw;display:flex;flex-direction:column;align-items:center;gap:14px;padding:22px 28px;border-radius:20px;background:rgba(22,15,10,0.96);border:2.5px solid #f0b95b;color:#fff6e2;box-shadow:0 22px 60px rgba(0,0,0,0.75),0 0 0 5px rgba(240,185,91,0.2);font-size:19px;font-weight:900;text-align:center;"
      >
        <span>{getDifficultyTier(props.difficultyTier).label}提议双方求和</span>
        <div style="display:flex;gap:12px;">
          <button
            type="button"
            class="junqi-btn junqi-btn-chip junqi-btn-chip-active"
            style="padding:9px 22px;font-size:15px;"
            onClick={() => props.onAccept()}
          >
            同意和棋
          </button>
          <button
            type="button"
            class="junqi-btn junqi-btn-chip"
            style="padding:9px 22px;font-size:15px;"
            onClick={() => props.onDecline()}
          >
            继续战斗
          </button>
        </div>
      </div>
    </Show>
  );
}
