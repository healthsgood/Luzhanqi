import { For } from 'solid-js';
import { DIFFICULTY_TIERS, DifficultyTierId, getDifficultyTier } from '../core/aiDifficulty';

export interface DifficultySelectorProps {
  value: DifficultyTierId;
  onChange: (tier: DifficultyTierId) => void;
}

export default function DifficultySelector(props: DifficultySelectorProps) {
  return (
    <div style="display:flex;flex-direction:column;gap:6px;">
      <div style="display:flex;justify-content:space-between;align-items:center;gap:10px;">
        <span style="color:#f2dfbc;font-weight:700;">对手难度</span>
        <span style="color:#d9c5a0;font-size:12px;">
          {getDifficultyTier(props.value).shortDesc}
        </span>
      </div>
      <div style="display:grid;grid-template-columns:repeat(5,1fr);gap:6px;">
        <For each={DIFFICULTY_TIERS}>
          {(tier) => (
            <button
              type="button"
              class={`junqi-btn junqi-btn-chip ${
                props.value === tier.id ? 'junqi-btn-chip-active' : ''
              }`}
              style="padding:6px 4px;font-size:13px;"
              onClick={() => props.onChange(tier.id)}
            >
              {tier.label}
            </button>
          )}
        </For>
      </div>
    </div>
  );
}
