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

  // Menu view: dead-level horizontal eye-line (zero keystone leaning on doors/walls!) with wide panoramic framing
  private readonly menuPos = new Vector3(0, 11.4, 21.5);
  private readonly menuTarget = new Vector3(0, 11.4, -13.3);

  // Play view: dynamically computed so the board NEVER overlaps the adaptive button dock
  // while filling the maximum possible area of the remaining safe viewport.
  private readonly playPos = new Vector3(0, 18.0, 0.01);
  private readonly playTarget = new Vector3(0, 0.0, 0.0);

  private currentBasePos = this.menuPos.clone();
  private currentBaseTarget = this.menuTarget.clone();

  private startPos = this.menuPos.clone();
  private startTarget = this.menuTarget.clone();
  private goalPos = this.menuPos.clone();
  private goalTarget = this.menuTarget.clone();

  private transitionElapsed = 1;
  private transitionDuration = 2.6;
  private breathTime = 0;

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
      // Keep the board immediately fitted & clear of the dock during window resizes
      this.goalPos.copy(this.playPos);
      this.goalTarget.copy(this.playTarget);
      if (this.transitionElapsed >= this.transitionDuration) {
        this.currentBasePos.copy(this.playPos);
        this.currentBaseTarget.copy(this.playTarget);
        this.camera.position.copy(this.playPos);
        this.camera.lookAt(this.playTarget);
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

    // Always center the board horizontally and maximize its size inside the screen
    const pxPerWorld = Math.min(availW / paperWidth, availH / paperDepth);
    const tanHalfFov = Math.tan(((this.camera.fov * Math.PI) / 180) * 0.5);
    const dist = viewportH / (2 * pxPerWorld * tanHalfFov);

    const offsetZ = isWide ? 0 : -(topDockH * 0.5) / pxPerWorld;
    this.playPos.set(0, dist, offsetZ + 0.01);
    this.playTarget.set(0, 0.0, offsetZ);
  }

  setViewMode(mode: CameraViewMode, instant = false): void {
    this.viewMode = mode;
    const pos = mode === 'menu' ? this.menuPos : this.playPos;
    const target = mode === 'menu' ? this.menuTarget : this.playTarget;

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
  }
}
