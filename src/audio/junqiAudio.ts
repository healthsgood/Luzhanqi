export class JunqiAudioManager {
  private ctx: AudioContext | null = null;
  private masterGain: GainNode | null = null;
  private sfxGain: GainNode | null = null;
  private eventGain: GainNode | null = null;
  private noiseBuffer: AudioBuffer | null = null;

  private activeVoices = 0;
  private readonly maxVoices = 8;

  constructor() {
    if (typeof window !== 'undefined') {
      document.addEventListener('visibilitychange', this.handleVisibilityChange);
    }
  }

  unlock(): void {
    if (typeof window === 'undefined') return;
    if (!this.ctx) {
      const AudioCtx =
        window.AudioContext ||
        (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
      if (!AudioCtx) return;
      this.ctx = new AudioCtx();

      this.masterGain = this.ctx.createGain();
      this.sfxGain = this.ctx.createGain();
      this.eventGain = this.ctx.createGain();

      this.sfxGain.connect(this.masterGain);
      this.eventGain.connect(this.masterGain);
      this.masterGain.connect(this.ctx.destination);

      this.masterGain.gain.value = 0.9;
      this.sfxGain.gain.value = 0.92;
      this.eventGain.gain.value = 0.78;

      this.noiseBuffer = this.createNoiseBuffer(1.0);
    }

    if (this.ctx.state === 'suspended') {
      void this.ctx.resume();
    }
  }

  /** Crisp hard-plastic piece landing/flipping on folded paper over dirt */
  playFlip(): void {
    if (!this.canPlayVoice() || !this.ctx || !this.sfxGain || !this.noiseBuffer) return;
    const now = this.ctx.currentTime;
    const jitter = 0.95 + Math.random() * 0.1;

    // 1. Short crisp paper tap (filtered noise)
    const nSrc = this.ctx.createBufferSource();
    nSrc.buffer = this.noiseBuffer;
    const bp = this.ctx.createBiquadFilter();
    bp.type = 'bandpass';
    bp.frequency.setValueAtTime(1950 * jitter, now);
    bp.Q.value = 1.6;
    const nEnv = this.ctx.createGain();
    nEnv.gain.setValueAtTime(0.001, now);
    nEnv.gain.linearRampToValueAtTime(0.28 * jitter, now + 0.008);
    nEnv.gain.exponentialRampToValueAtTime(0.001, now + 0.095);
    nSrc.connect(bp).connect(nEnv).connect(this.sfxGain);
    this.trackVoice(nSrc, now, 0.11);

    // 2. Warm low-mid body thump (dampened by paper sheet)
    const osc = this.ctx.createOscillator();
    osc.type = 'triangle';
    osc.frequency.setValueAtTime(220 * jitter, now);
    osc.frequency.exponentialRampToValueAtTime(92 * jitter, now + 0.08);
    const oEnv = this.ctx.createGain();
    oEnv.gain.setValueAtTime(0.22 * jitter, now);
    oEnv.gain.exponentialRampToValueAtTime(0.001, now + 0.09);
    osc.connect(oEnv).connect(this.sfxGain);
    this.trackVoice(osc, now, 0.1);
  }

  /** Subtle selection pickup tick */
  playSelect(): void {
    if (!this.canPlayVoice() || !this.ctx || !this.sfxGain) return;
    const now = this.ctx.currentTime;
    const jitter = 0.95 + Math.random() * 0.1;
    const osc = this.ctx.createOscillator();
    osc.type = 'sine';
    osc.frequency.setValueAtTime(420 * jitter, now);
    osc.frequency.exponentialRampToValueAtTime(280 * jitter, now + 0.045);
    const env = this.ctx.createGain();
    env.gain.setValueAtTime(0.11, now);
    env.gain.exponentialRampToValueAtTime(0.001, now + 0.05);
    osc.connect(env).connect(this.sfxGain);
    this.trackVoice(osc, now, 0.06);
  }

  /** Gentle rough paper sliding friction scaled to movement duration */
  playSlide(durationSec = 0.36): void {
    if (!this.canPlayVoice() || !this.ctx || !this.sfxGain || !this.noiseBuffer) return;
    const now = this.ctx.currentTime;
    const src = this.ctx.createBufferSource();
    src.buffer = this.noiseBuffer;
    src.loop = true;

    const bp = this.ctx.createBiquadFilter();
    bp.type = 'bandpass';
    bp.frequency.setValueAtTime(1150, now);
    bp.frequency.linearRampToValueAtTime(1550, now + durationSec * 0.5);
    bp.frequency.linearRampToValueAtTime(980, now + durationSec);
    bp.Q.value = 0.9;

    const env = this.ctx.createGain();
    env.gain.setValueAtTime(0.001, now);
    env.gain.linearRampToValueAtTime(0.11, now + 0.05);
    env.gain.setValueAtTime(0.09, now + Math.max(0.06, durationSec - 0.08));
    env.gain.exponentialRampToValueAtTime(0.001, now + durationSec);

    src.connect(bp).connect(env).connect(this.sfxGain);
    this.trackVoice(src, now, durationSec + 0.02);
  }

  /** Piece capture impact */
  playCapture(): void {
    this.playFlip();
    if (!this.canPlayVoice() || !this.ctx || !this.eventGain) return;
    const now = this.ctx.currentTime;
    const osc = this.ctx.createOscillator();
    osc.type = 'triangle';
    osc.frequency.setValueAtTime(185, now);
    osc.frequency.exponentialRampToValueAtTime(68, now + 0.16);
    const env = this.ctx.createGain();
    env.gain.setValueAtTime(0.32, now);
    env.gain.exponentialRampToValueAtTime(0.001, now + 0.18);
    osc.connect(env).connect(this.eventGain);
    this.trackVoice(osc, now, 0.2);
  }

  /** Bomb or equal-rank mutual destruction */
  playExplosion(): void {
    if (!this.canPlayVoice() || !this.ctx || !this.eventGain || !this.noiseBuffer) return;
    const now = this.ctx.currentTime;
    const nSrc = this.ctx.createBufferSource();
    nSrc.buffer = this.noiseBuffer;
    const lp = this.ctx.createBiquadFilter();
    lp.type = 'lowpass';
    lp.frequency.setValueAtTime(680, now);
    lp.frequency.exponentialRampToValueAtTime(120, now + 0.42);
    const env = this.ctx.createGain();
    env.gain.setValueAtTime(0.45, now);
    env.gain.exponentialRampToValueAtTime(0.001, now + 0.45);
    nSrc.connect(lp).connect(env).connect(this.eventGain);
    this.trackVoice(nSrc, now, 0.48);

    const osc = this.ctx.createOscillator();
    osc.type = 'sine';
    osc.frequency.setValueAtTime(110, now);
    osc.frequency.exponentialRampToValueAtTime(34, now + 0.36);
    const oEnv = this.ctx.createGain();
    oEnv.gain.setValueAtTime(0.4, now);
    oEnv.gain.exponentialRampToValueAtTime(0.001, now + 0.38);
    osc.connect(oEnv).connect(this.eventGain);
    this.trackVoice(osc, now, 0.4);
  }

  /** Crisp chime when engineer clears a landmine or exposes the flag */
  playSpecialChime(): void {
    if (!this.canPlayVoice() || !this.ctx || !this.eventGain) return;
    const now = this.ctx.currentTime;
    const notes = [523.25, 659.25];
    notes.forEach((freq, i) => {
      if (!this.ctx || !this.eventGain) return;
      const osc = this.ctx.createOscillator();
      osc.type = 'triangle';
      const t = now + i * 0.085;
      osc.frequency.setValueAtTime(freq, t);
      const env = this.ctx.createGain();
      env.gain.setValueAtTime(0.001, t);
      env.gain.linearRampToValueAtTime(0.18, t + 0.02);
      env.gain.exponentialRampToValueAtTime(0.001, t + 0.28);
      osc.connect(env).connect(this.eventGain);
      this.trackVoice(osc, t, 0.3);
    });
  }

  /** Dignified brass horn double-note when Commander (司令) is revealed */
  playCommanderReveal(): void {
    if (!this.canPlayVoice() || !this.ctx || !this.eventGain) return;
    const now = this.ctx.currentTime;
    [293.66, 440.0].forEach((freq, i) => {
      if (!this.ctx || !this.eventGain) return;
      const osc = this.ctx.createOscillator();
      osc.type = 'sawtooth';
      const lp = this.ctx.createBiquadFilter();
      lp.type = 'lowpass';
      lp.frequency.setValueAtTime(950, now + i * 0.11);
      osc.frequency.setValueAtTime(freq, now + i * 0.11);
      const env = this.ctx.createGain();
      const t = now + i * 0.11;
      env.gain.setValueAtTime(0.001, t);
      env.gain.linearRampToValueAtTime(0.14, t + 0.03);
      env.gain.exponentialRampToValueAtTime(0.001, t + 0.42);
      osc.connect(lp).connect(env).connect(this.eventGain);
      this.trackVoice(osc, t, 0.44);
    });
  }

  /** Crisp metallic click when Engineer (工兵) is revealed */
  playEngineerReveal(): void {
    if (!this.canPlayVoice() || !this.ctx || !this.eventGain) return;
    const now = this.ctx.currentTime;
    const osc = this.ctx.createOscillator();
    osc.type = 'triangle';
    osc.frequency.setValueAtTime(660, now);
    osc.frequency.exponentialRampToValueAtTime(990, now + 0.07);
    const env = this.ctx.createGain();
    env.gain.setValueAtTime(0.14, now);
    env.gain.exponentialRampToValueAtTime(0.001, now + 0.18);
    osc.connect(env).connect(this.eventGain);
    this.trackVoice(osc, now, 0.2);
  }

  /** Heavy metallic alert thud when Bomb or Landmine is revealed */
  playDangerReveal(isBomb: boolean): void {
    if (!this.canPlayVoice() || !this.ctx || !this.eventGain) return;
    const now = this.ctx.currentTime;
    const osc = this.ctx.createOscillator();
    osc.type = isBomb ? 'sawtooth' : 'triangle';
    const lp = this.ctx.createBiquadFilter();
    lp.type = 'lowpass';
    lp.frequency.setValueAtTime(isBomb ? 600 : 480, now);
    osc.frequency.setValueAtTime(isBomb ? 190 : 145, now);
    osc.frequency.exponentialRampToValueAtTime(isBomb ? 78 : 66, now + 0.26);
    const env = this.ctx.createGain();
    env.gain.setValueAtTime(0.2, now);
    env.gain.exponentialRampToValueAtTime(0.001, now + 0.28);
    osc.connect(lp).connect(env).connect(this.eventGain);
    this.trackVoice(osc, now, 0.3);
  }

  /** Metallic clash for equal-rank mutual destruction */
  playEqualClash(): void {
    if (!this.canPlayVoice() || !this.ctx || !this.eventGain || !this.noiseBuffer) return;
    const now = this.ctx.currentTime;
    const nSrc = this.ctx.createBufferSource();
    nSrc.buffer = this.noiseBuffer;
    const hp = this.ctx.createBiquadFilter();
    hp.type = 'bandpass';
    hp.frequency.setValueAtTime(2200, now);
    hp.Q.value = 2.4;
    const nEnv = this.ctx.createGain();
    nEnv.gain.setValueAtTime(0.24, now);
    nEnv.gain.exponentialRampToValueAtTime(0.001, now + 0.16);
    nSrc.connect(hp).connect(nEnv).connect(this.eventGain);
    this.trackVoice(nSrc, now, 0.18);

    [330, 311.13].forEach((f) => {
      if (!this.ctx || !this.eventGain) return;
      const osc = this.ctx.createOscillator();
      osc.type = 'triangle';
      osc.frequency.setValueAtTime(f, now);
      osc.frequency.exponentialRampToValueAtTime(140, now + 0.24);
      const env = this.ctx.createGain();
      env.gain.setValueAtTime(0.18, now);
      env.gain.exponentialRampToValueAtTime(0.001, now + 0.26);
      osc.connect(env).connect(this.eventGain);
      this.trackVoice(osc, now, 0.28);
    });
  }

  /** Crisp mechanical disarm click + chime when Engineer clears a landmine */
  playMineDisarm(): void {
    if (!this.canPlayVoice() || !this.ctx || !this.eventGain) return;
    const now = this.ctx.currentTime;
    [523.25, 659.25, 783.99].forEach((freq, i) => {
      if (!this.ctx || !this.eventGain) return;
      const osc = this.ctx.createOscillator();
      osc.type = 'triangle';
      const t = now + i * 0.065;
      osc.frequency.setValueAtTime(freq, t);
      const env = this.ctx.createGain();
      env.gain.setValueAtTime(0.001, t);
      env.gain.linearRampToValueAtTime(0.16, t + 0.015);
      env.gain.exponentialRampToValueAtTime(0.001, t + 0.24);
      osc.connect(env).connect(this.eventGain);
      this.trackVoice(osc, t, 0.26);
    });
  }

  /** Heroic 3-note ascending brass fanfare when all 3 enemy mines are cleared! */
  playAllMinesCleared(): void {
    if (!this.canPlayVoice() || !this.ctx || !this.eventGain) return;
    const now = this.ctx.currentTime;
    [392.0, 523.25, 659.25].forEach((freq, i) => {
      if (!this.ctx || !this.eventGain) return;
      const osc = this.ctx.createOscillator();
      osc.type = 'sawtooth';
      const lp = this.ctx.createBiquadFilter();
      lp.type = 'lowpass';
      const t = now + i * 0.12;
      lp.frequency.setValueAtTime(1150, t);
      osc.frequency.setValueAtTime(freq, t);
      const env = this.ctx.createGain();
      env.gain.setValueAtTime(0.001, t);
      env.gain.linearRampToValueAtTime(0.16, t + 0.03);
      env.gain.exponentialRampToValueAtTime(0.001, t + 0.48);
      osc.connect(lp).connect(env).connect(this.eventGain);
      this.trackVoice(osc, t, 0.5);
    });
  }

  /** Triumphant flag capture victory horn fanfare */
  playFlagVictory(): void {
    if (!this.canPlayVoice() || !this.ctx || !this.eventGain) return;
    const now = this.ctx.currentTime;
    const notes = [392.0, 523.25, 659.25, 783.99, 1046.5];
    notes.forEach((freq, i) => {
      if (!this.ctx || !this.eventGain) return;
      const osc = this.ctx.createOscillator();
      osc.type = i === notes.length - 1 ? 'sawtooth' : 'triangle';
      const lp = this.ctx.createBiquadFilter();
      lp.type = 'lowpass';
      const t = now + i * 0.11;
      lp.frequency.setValueAtTime(1400, t);
      osc.frequency.setValueAtTime(freq, t);
      const env = this.ctx.createGain();
      env.gain.setValueAtTime(0.001, t);
      env.gain.linearRampToValueAtTime(i === notes.length - 1 ? 0.18 : 0.2, t + 0.03);
      env.gain.exponentialRampToValueAtTime(0.001, t + (i === notes.length - 1 ? 0.95 : 0.36));
      osc.connect(lp).connect(env).connect(this.eventGain);
      this.trackVoice(osc, t, i === notes.length - 1 ? 1.0 : 0.4);
    });
  }

  /** Match end fanfare */
  playResult(win: boolean): void {
    if (!this.canPlayVoice() || !this.ctx || !this.eventGain) return;
    const now = this.ctx.currentTime;
    const notes = win ? [523.25, 659.25, 783.99, 1046.5] : [392.0, 349.23, 311.13, 261.63];
    notes.forEach((freq, i) => {
      if (!this.ctx || !this.eventGain) return;
      const osc = this.ctx.createOscillator();
      osc.type = 'triangle';
      const t = now + i * 0.13;
      osc.frequency.setValueAtTime(freq, t);
      const env = this.ctx.createGain();
      env.gain.setValueAtTime(0.001, t);
      env.gain.linearRampToValueAtTime(0.22, t + 0.03);
      env.gain.exponentialRampToValueAtTime(0.001, t + 0.45);
      osc.connect(env).connect(this.eventGain);
      this.trackVoice(osc, t, 0.48);
    });
  }

  dispose(): void {
    if (typeof window !== 'undefined') {
      document.removeEventListener('visibilitychange', this.handleVisibilityChange);
    }
    if (this.ctx) {
      void this.ctx.close();
      this.ctx = null;
    }
  }

  private handleVisibilityChange = (): void => {
    if (!this.ctx) return;
    if (!document.hidden && this.ctx.state === 'suspended') {
      void this.ctx.resume();
    }
  };

  private canPlayVoice(): boolean {
    return this.ctx !== null && this.activeVoices < this.maxVoices;
  }

  private trackVoice(node: AudioScheduledSourceNode, start: number, duration: number): void {
    this.activeVoices++;
    node.onended = () => {
      this.activeVoices = Math.max(0, this.activeVoices - 1);
    };
    node.start(start);
    node.stop(start + duration);
  }

  private createNoiseBuffer(seconds: number): AudioBuffer {
    const rate = this.ctx!.sampleRate;
    const len = Math.floor(rate * seconds);
    const buffer = this.ctx!.createBuffer(1, len, rate);
    const data = buffer.getChannelData(0);
    for (let i = 0; i < len; i++) {
      data[i] = Math.random() * 2 - 1;
    }
    return buffer;
  }
}
