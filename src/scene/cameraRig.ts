import { PerspectiveCamera, Vector3 } from 'three';
import { BOARD_LAYOUT } from './boardLayout';

export type CameraViewMode = 'menu' | 'play';

function easeInOutCubic(t: number): number {
  return t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2;
}

export class FixedCameraRig {
  readonly camera: PerspectiveCamera;
  breathingEnabled = false;
  viewMode: CameraViewMode = 'menu';
  private isDramaticTilt = false;

  // Menu view: dead-level horizontal eye-line (zero keystone leaning on doors/walls!) with wide panoramic framing
  private readonly menuPos = new Vector3(0, 11.4, 21.5);
  private readonly menuTarget = new Vector3(0, 11.4, -13.3);

  // Play view: pure 90° overhead for effortless legibility & accurate tapping
  private readonly playPos = new Vector3(0, 18.0, 0.01);
  private readonly playTarget = new Vector3(0, 0.0, 0.0);

  // Dramatic 45° tabletop diorama view (used on Match End: Victory / Defeat / Draw)
  private readonly endTiltPos = new Vector3(0, 12.6, 12.6);
  private readonly endTiltTarget = new Vector3(0, 0.0, 0.0);

  private currentBasePos = this.menuPos.clone();
  private currentBaseTarget = this.menuTarget.clone();

  private startPos = this.menuPos.clone();
  private startTarget = this.menuTarget.clone();
  private goalPos = this.menuPos.clone();
  private goalTarget = this.menuTarget.clone();

  private transitionElapsed = 1;
  private transitionDuration = 2.6;
  private breathTime = 0;

  // Snappy left-right roll wobble shake (e.g. Bomb mutual destruction)
  private rollShakeAge = 0;
  private rollShakeDuration = 0;
  private rollShakeMaxRad = 0;

  constructor(viewportW: number, viewportH: number) {
    const aspect = Math.max(0.3, viewportW / Math.max(1, viewportH));
    this.camera = new PerspectiveCamera(42, aspect, 0.2, 120);
    this.computePlayFraming(viewportW, viewportH);
    this.camera.position.copy(this.menuPos);
    this.camera.lookAt(this.menuTarget);
  }

  resize(viewportW: number, viewportH: number): void {
    const w = Math.max(1, viewportW);
    const h = Math.max(1, viewportH);
    const aspect = Math.max(0.3, w / h);
    this.camera.aspect = aspect;
    this.camera.fov = aspect < 0.7 ? 48 : aspect < 1.25 ? 45 : 42;
    this.camera.updateProjectionMatrix();

    this.computePlayFraming(w, h);

    if (this.viewMode === 'play') {
      const targetPos = this.isDramaticTilt ? this.endTiltPos : this.playPos;
      const targetLook = this.isDramaticTilt ? this.endTiltTarget : this.playTarget;
      this.goalPos.copy(targetPos);
      this.goalTarget.copy(targetLook);
      if (this.transitionElapsed >= this.transitionDuration) {
        this.currentBasePos.copy(targetPos);
        this.currentBaseTarget.copy(targetLook);
        this.camera.position.copy(targetPos);
        this.camera.lookAt(targetLook);
      }
    }
  }

  private computePlayFraming(viewportW: number, viewportH: number): void {
    const { paperWidth, paperDepth } = BOARD_LAYOUT;
    const isWide = viewportW / viewportH >= 0.95;

    const margin = 14;
    const topDockH = isWide ? 0 : 62;

    const availW = Math.max(120, viewportW - margin * 2);
    const availH = Math.max(120, viewportH - topDockH - margin * 2);

    // Pure 90° straight top-down play view, always centered & maximized
    const pxPerWorld = Math.min(availW / paperWidth, availH / paperDepth);
    const tanHalfFov = Math.tan(((this.camera.fov * Math.PI) / 180) * 0.5);
    const dist = viewportH / (2 * pxPerWorld * tanHalfFov);

    const offsetZ = isWide ? 0 : -(topDockH * 0.5) / pxPerWorld;
    this.playPos.set(0, dist, offsetZ + 0.01);
    this.playTarget.set(0, 0.0, offsetZ);

    // Dramatic 45° diorama angle for match end
    const tiltRad = (45 * Math.PI) / 180;
    const tiltedDist = dist * 0.96;
    this.endTiltPos.set(0, Math.cos(tiltRad) * tiltedDist, offsetZ + Math.sin(tiltRad) * tiltedDist);
    this.endTiltTarget.set(0, 0.0, offsetZ);
  }

  setViewMode(mode: CameraViewMode, instant = false): void {
    this.viewMode = mode;
    if (mode === 'menu') {
      this.isDramaticTilt = false;
    }
    const pos = mode === 'menu' ? this.menuPos : this.isDramaticTilt ? this.endTiltPos : this.playPos;
    const target = mode === 'menu' ? this.menuTarget : this.isDramaticTilt ? this.endTiltTarget : this.playTarget;

    if (instant) {
      this.currentBasePos.copy(pos);
      this.currentBaseTarget.copy(target);
      this.startPos.copy(pos);
      this.startTarget.copy(target);
      this.goalPos.copy(pos);
      this.goalTarget.copy(target);
      this.transitionElapsed = this.transitionDuration;
      this.camera.position.copy(pos);
      this.camera.lookAt(target);
      return;
    }

    this.startPos.copy(this.currentBasePos);
    this.startTarget.copy(this.currentBaseTarget);
    this.goalPos.copy(pos);
    this.goalTarget.copy(target);
    this.transitionElapsed = 0;
    this.transitionDuration = 2.6;
  }

  setDramaticTilt(enabled: boolean): void {
    if (enabled) this.rollShakeDuration = 0;
    if (this.isDramaticTilt === enabled) return;
    this.isDramaticTilt = enabled;
    if (this.viewMode !== 'play') return;

    const pos = enabled ? this.endTiltPos : this.playPos;
    const target = enabled ? this.endTiltTarget : this.playTarget;
    this.startPos.copy(this.currentBasePos);
    this.startTarget.copy(this.currentBaseTarget);
    this.goalPos.copy(pos);
    this.goalTarget.copy(target);
    this.transitionElapsed = 0;
    this.transitionDuration = enabled ? 1.8 : 1.2;
  }

  /**
   * Snappy decaying left-right camera roll wobble for bomb explosions.
   */
  triggerRollShake(maxDeg = 5.5, durationSec = 0.42): void {
    if (this.viewMode !== 'play' || this.isDramaticTilt) return;
    this.rollShakeAge = 0;
    this.rollShakeDuration = durationSec;
    this.rollShakeMaxRad = (maxDeg * Math.PI) / 180;
  }

  update(dt: number): void {
    if (this.transitionElapsed < this.transitionDuration) {
      this.transitionElapsed = Math.min(this.transitionDuration, this.transitionElapsed + dt);
      const t = easeInOutCubic(this.transitionElapsed / this.transitionDuration);
      this.currentBasePos.lerpVectors(this.startPos, this.goalPos, t);
      this.currentBaseTarget.lerpVectors(this.startTarget, this.goalTarget, t);
    }

    let swayX = 0;
    let swayY = 0;
    if (this.breathingEnabled) {
      this.breathTime += dt;
      swayX = Math.sin(this.breathTime * 0.42) * 0.12;
      swayY = Math.cos(this.breathTime * 0.28) * 0.05;
    }

    this.camera.position.set(
      this.currentBasePos.x + swayX,
      this.currentBasePos.y + swayY,
      this.currentBasePos.z
    );
    this.camera.lookAt(
      this.currentBaseTarget.x + swayX * 0.25,
      this.currentBaseTarget.y,
      this.currentBaseTarget.z
    );

    if (this.rollShakeDuration > 0) {
      this.rollShakeAge += dt;
      if (this.rollShakeAge >= this.rollShakeDuration) {
        this.rollShakeDuration = 0;
      } else {
        const progress = this.rollShakeAge / this.rollShakeDuration;
        const decay = (1 - progress) * (1 - progress);
        this.camera.rotation.z += Math.sin(progress * Math.PI * 7) * this.rollShakeMaxRad * decay;
      }
    }
  }
}
