import {
  BoxGeometry,
  CylinderGeometry,
  DoubleSide,
  Group,
  Mesh,
  MeshBasicMaterial,
  MeshStandardMaterial,
  PlaneGeometry,
  RingGeometry,
  Scene,
  SphereGeometry,
  Vector3
} from 'three';
import { Side } from '../core/enums';

interface ActivePopup {
  group: Group;
  age: number;
  duration: number;
  baseY: number;
  kind: 'flag' | 'bomb' | 'mine' | 'victory_flag';
  waveMesh?: Mesh;
  sparkMesh?: Mesh;
}

interface ActiveRing {
  mesh: Mesh;
  mat: MeshBasicMaterial;
  age: number;
  duration: number;
  maxScale: number;
  startOpacity: number;
}

interface ActiveParticle {
  mesh: Mesh;
  mat: MeshBasicMaterial;
  vel: Vector3;
  rotSpeed: Vector3;
  gravity: number;
  age: number;
  duration: number;
  shrink: boolean;
}

function easeOutBack(t: number): number {
  const c1 = 1.4;
  const c3 = c1 + 1;
  return 1 + c3 * Math.pow(t - 1, 3) + c1 * Math.pow(t - 1, 2);
}

/**
 * Lightweight procedural 3D special effects manager (WebGPU/WebGL2 safe, zero external textures).
 * Handles:
 * 1. Pop-up 3D Flag, Bomb, Landmine models on flip reveal
 * 2. Commander & Engineer reveal halos
 * 3. Bomb mutual-destruction fireball + shockwave + debris
 * 4. Equal-rank metallic clash sparks
 * 5. Engineer mine-disarm pop & green clearance ring
 * 6. All 3 mines cleared golden celebration wave
 * 7. Persistent Victory Flag + gentle celebration confetti
 */
export class SpecialEffectsManager {
  private readonly scene: Scene;
  private readonly root = new Group();
  private readonly popups: ActivePopup[] = [];
  private readonly rings: ActiveRing[] = [];
  private readonly particles: ActiveParticle[] = [];

  // Shared lightweight geometries
  private readonly ringGeo = new RingGeometry(0.18, 0.42, 28);
  private readonly poleGeo = new CylinderGeometry(0.035, 0.045, 1.8, 10);
  private readonly finialGeo = new SphereGeometry(0.08, 10, 8);
  private readonly flagClothGeo = new PlaneGeometry(1.15, 0.68, 4, 1);
  private readonly bombBodyGeo = new SphereGeometry(0.42, 16, 12);
  private readonly bombCapGeo = new CylinderGeometry(0.14, 0.17, 0.14, 12);
  private readonly fuseGeo = new CylinderGeometry(0.03, 0.03, 0.24, 6);
  private readonly sparkGeo = new SphereGeometry(0.09, 8, 6);
  private readonly mineBodyGeo = new CylinderGeometry(0.46, 0.5, 0.22, 18);
  private readonly mineCapGeo = new CylinderGeometry(0.24, 0.26, 0.09, 12);
  private readonly rivetGeo = new CylinderGeometry(0.045, 0.045, 0.07, 8);
  private readonly debrisGeo = new BoxGeometry(0.14, 0.14, 0.14);
  private readonly confettiGeo = new PlaneGeometry(0.2, 0.12);
  private readonly fireballGeo = new SphereGeometry(0.46, 14, 10);

  // Shared base materials
  private readonly woodMat = new MeshStandardMaterial({ color: 0x6f4b2a, roughness: 0.78 });
  private readonly goldMat = new MeshStandardMaterial({ color: 0xe3b857, roughness: 0.34, metalness: 0.72 });
  private readonly castIronMat = new MeshStandardMaterial({ color: 0x26292e, roughness: 0.56, metalness: 0.42 });
  private readonly mineOliveMat = new MeshStandardMaterial({ color: 0x45583a, roughness: 0.64, metalness: 0.28 });
  private readonly fuseMat = new MeshStandardMaterial({ color: 0xb99d6e, roughness: 0.92 });
  private readonly redFlagMat = new MeshStandardMaterial({ color: 0xc92a22, roughness: 0.78, side: DoubleSide });
  private readonly blueFlagMat = new MeshStandardMaterial({ color: 0x1e56a0, roughness: 0.78, side: DoubleSide });
  private readonly sparkMat = new MeshBasicMaterial({ color: 0xffb347 });

  private confettiTimer = 0;
  private victoryActive = false;
  private victorySide: Side = Side.Red;

  constructor(scene: Scene) {
    this.scene = scene;
    this.ringGeo.rotateX(-Math.PI * 0.5);
    this.scene.add(this.root);
  }

  /** Clear persistent victory flag / active particles (e.g. on New Game or Undo) */
  clearAll(): void {
    this.victoryActive = false;
    for (const p of this.popups) this.root.remove(p.group);
    this.popups.length = 0;
    for (const r of this.rings) {
      this.root.remove(r.mesh);
      r.mat.dispose();
    }
    this.rings.length = 0;
    for (const pt of this.particles) {
      this.root.remove(pt.mesh);
      pt.mat.dispose();
    }
    this.particles.length = 0;
  }

  /** 1. Pop-up 3D Flag on flip reveal */
  spawnFlagPopup(pos: Vector3, side: Side, persistent = false): void {
    const group = new Group();
    group.position.set(pos.x, pos.y + 0.1, pos.z);
    if (persistent) group.scale.set(1.35, 1.35, 1.35);

    const pole = new Mesh(this.poleGeo, this.woodMat);
    pole.position.y = 0.9;
    pole.castShadow = true;
    group.add(pole);

    const finial = new Mesh(this.finialGeo, this.goldMat);
    finial.position.y = 1.84;
    group.add(finial);

    const cloth = new Mesh(this.flagClothGeo, side === Side.Red ? this.redFlagMat : this.blueFlagMat);
    cloth.position.set(0.58, 1.44, 0);
    cloth.castShadow = true;
    group.add(cloth);

    this.root.add(group);
    this.popups.push({
      group,
      age: 0,
      duration: persistent ? Infinity : 1.75,
      baseY: pos.y + 0.1,
      kind: persistent ? 'victory_flag' : 'flag',
      waveMesh: cloth
    });

    this.spawnRing(pos, side === Side.Red ? 0xe53935 : 0x42a5f5, persistent ? 3.8 : 2.3, 0.55, 0.82);
  }

  /** 1. Pop-up 3D Bomb on flip reveal */
  spawnBombPopup(pos: Vector3): void {
    const group = new Group();
    group.position.set(pos.x, pos.y + 0.45, pos.z);

    const body = new Mesh(this.bombBodyGeo, this.castIronMat);
    body.castShadow = true;
    group.add(body);

    const cap = new Mesh(this.bombCapGeo, this.goldMat);
    cap.position.y = 0.44;
    group.add(cap);

    const fuse = new Mesh(this.fuseGeo, this.fuseMat);
    fuse.position.set(0.06, 0.62, 0);
    fuse.rotation.z = -0.36;
    group.add(fuse);

    const spark = new Mesh(this.sparkGeo, this.sparkMat);
    spark.position.set(0.11, 0.74, 0);
    group.add(spark);

    this.root.add(group);
    this.popups.push({
      group,
      age: 0,
      duration: 1.4,
      baseY: pos.y + 0.48,
      kind: 'bomb',
      sparkMesh: spark
    });

    this.spawnRing(pos, 0xff8a65, 2.1, 0.48, 0.78);
  }

  /** 1. Pop-up 3D Landmine on flip reveal */
  spawnMinePopup(pos: Vector3): void {
    const group = new Group();
    group.position.set(pos.x, pos.y + 0.2, pos.z);

    const body = new Mesh(this.mineBodyGeo, this.mineOliveMat);
    body.castShadow = true;
    group.add(body);

    const cap = new Mesh(this.mineCapGeo, this.goldMat);
    cap.position.y = 0.14;
    group.add(cap);

    for (let i = 0; i < 3; i++) {
      const ang = (i / 3) * Math.PI * 2;
      const rivet = new Mesh(this.rivetGeo, this.castIronMat);
      rivet.position.set(Math.cos(ang) * 0.34, 0.12, Math.sin(ang) * 0.34);
      group.add(rivet);
    }

    this.root.add(group);
    this.popups.push({
      group,
      age: 0,
      duration: 1.35,
      baseY: pos.y + 0.28,
      kind: 'mine'
    });

    this.spawnRing(pos, 0xffca28, 2.0, 0.46, 0.76);
  }

  /** Non-occluding ground reveal ring for Flag (军旗) */
  spawnFlagReveal(pos: Vector3, side: Side): void {
    const color = side === Side.Red ? 0xe53935 : 0x42a5f5;
    this.spawnRing(pos, color, 2.8, 0.65, 0.9);
    this.spawnRing(pos, 0xffd54f, 2.0, 0.48, 0.8);
    this.spawnRadialParticles(pos, color, 8, 2.2, 0.48, true);
  }

  /** Non-occluding ground reveal ring for Bomb (炸弹) & Landmine (地雷) */
  spawnDangerReveal(pos: Vector3, isBomb: boolean): void {
    const color = isBomb ? 0xff7043 : 0xffca28;
    this.spawnRing(pos, color, 2.5, 0.55, 0.88);
    this.spawnRadialParticles(pos, color, 6, 1.9, 0.4, true);
  }

  /** 1. Commander reveal golden double ring */
  spawnCommanderReveal(pos: Vector3): void {
    this.spawnRing(pos, 0xffd54f, 3.0, 0.65, 0.92);
    this.spawnRing(pos, 0xfff3c4, 2.1, 0.48, 0.85);
    this.spawnRadialParticles(pos, 0xffd54f, 10, 2.6, 0.52, true);
  }

  /** 1. Engineer reveal crisp emerald-jade ring */
  spawnEngineerReveal(pos: Vector3): void {
    this.spawnRing(pos, 0x4db6ac, 2.4, 0.5, 0.85);
    this.spawnRadialParticles(pos, 0x80cbc4, 7, 2.0, 0.42, true);
  }

  /** 2a. Bomb mutual destruction fireball + debris + shockwaves */
  spawnBombExplosion(pos: Vector3): void {
    this.spawnRing(pos, 0xff7043, 4.2, 0.55, 0.95);
    this.spawnRing(pos, 0xffd54f, 2.8, 0.42, 0.9);

    // Expanding fireball puff
    const fbMat = new MeshBasicMaterial({ color: 0xff8f00, transparent: true, opacity: 0.92 });
    const fb = new Mesh(this.fireballGeo, fbMat);
    fb.position.set(pos.x, pos.y + 0.4, pos.z);
    this.root.add(fb);
    this.particles.push({
      mesh: fb,
      mat: fbMat,
      vel: new Vector3(0, 1.4, 0),
      rotSpeed: new Vector3(0, 0, 0),
      gravity: 0,
      age: 0,
      duration: 0.42,
      shrink: true
    });

    this.spawnRadialParticles(pos, 0xffa726, 12, 4.4, 0.62, true);
    this.spawnRadialParticles(pos, 0x3b3531, 8, 3.6, 0.72, false);
  }

  /** 2b. Equal-rank clash bright sparks */
  spawnEqualClash(pos: Vector3): void {
    this.spawnRing(pos, 0xfff0b3, 2.9, 0.44, 0.92);
    this.spawnRing(pos, 0xffb74d, 2.0, 0.34, 0.85);
    this.spawnRadialParticles(pos, 0xffe082, 12, 3.5, 0.48, true);
  }

  /** 3. Engineer disarms landmine (non-occluding green ring + particles) */
  spawnMineDisarm(pos: Vector3): void {
    this.spawnRing(pos, 0x66bb6a, 3.0, 0.6, 0.92);
    this.spawnRing(pos, 0xa5d6a7, 2.1, 0.45, 0.82);
    this.spawnRadialParticles(pos, 0x81c784, 10, 2.8, 0.55, true);
  }

  /** 4. All 3 enemy mines cleared golden celebration wave */
  spawnAllMinesCleared(centerPos: Vector3): void {
    this.spawnRing(centerPos, 0xffd54f, 6.2, 0.95, 0.9);
    this.spawnRing(centerPos, 0xffe082, 4.4, 0.72, 0.82);
    this.spawnRadialParticles(centerPos, 0xffd54f, 16, 4.2, 0.85, true);
  }

  /** 5. Victory flag capture celebration + persistent waving banner */
  spawnVictoryFlag(pos: Vector3, side: Side): void {
    this.victoryActive = true;
    this.victorySide = side;
    this.spawnFlagPopup(pos, side, true);
    this.spawnRing(pos, 0xffd54f, 5.4, 0.95, 0.95);
    this.spawnConfettiBurst(pos, 24);
  }

  update(dt: number): void {
    // Update pop-up 3D models
    for (let i = this.popups.length - 1; i >= 0; i--) {
      const p = this.popups[i];
      p.age += dt;

      if (p.kind === 'victory_flag') {
        const popT = Math.min(1, p.age / 0.48);
        const s = Math.max(0.01, easeOutBack(popT)) * 1.35;
        p.group.scale.set(s, s, s);
        if (p.waveMesh) {
          p.waveMesh.rotation.y = Math.sin(p.age * 4.2) * 0.24;
        }
        continue;
      }

      const norm = p.age / p.duration;
      if (norm >= 1) {
        this.root.remove(p.group);
        this.popups.splice(i, 1);
        continue;
      }

      // Snappy pop-in, lively idle, smooth shrink-out
      let scale = 1;
      if (norm < 0.22) scale = Math.max(0.01, easeOutBack(norm / 0.22));
      else if (norm > 0.78) scale = Math.max(0.01, (1 - norm) / 0.22);
      p.group.scale.set(scale, scale, scale);

      if (p.kind === 'flag' && p.waveMesh) {
        p.waveMesh.rotation.y = Math.sin(p.age * 6.5) * 0.28;
      } else if (p.kind === 'bomb') {
        p.group.rotation.y += dt * 1.6;
        p.group.position.y = p.baseY + Math.sin(p.age * 5) * 0.08;
        if (p.sparkMesh) {
          const fl = 0.75 + Math.sin(p.age * 36) * 0.35;
          p.sparkMesh.scale.set(fl, fl, fl);
        }
      } else if (p.kind === 'mine') {
        p.group.rotation.y += dt * 1.2;
        p.group.position.y = p.baseY + Math.sin(p.age * 6) * 0.06;
      }
    }

    // Update expanding shockwave rings
    for (let i = this.rings.length - 1; i >= 0; i--) {
      const r = this.rings[i];
      r.age += dt;
      const t = Math.min(1, r.age / r.duration);
      const s = 0.6 + t * r.maxScale;
      r.mesh.scale.set(s, 1, s);
      r.mat.opacity = (1 - t) * r.startOpacity;
      if (t >= 1) {
        this.root.remove(r.mesh);
        r.mat.dispose();
        this.rings.splice(i, 1);
      }
    }

    // Update flying debris / sparks / confetti
    for (let i = this.particles.length - 1; i >= 0; i--) {
      const pt = this.particles[i];
      pt.age += dt;
      const t = Math.min(1, pt.age / pt.duration);
      pt.vel.y -= pt.gravity * dt;
      pt.mesh.position.addScaledVector(pt.vel, dt);
      pt.mesh.rotation.x += pt.rotSpeed.x * dt;
      pt.mesh.rotation.y += pt.rotSpeed.y * dt;
      pt.mesh.rotation.z += pt.rotSpeed.z * dt;
      if (pt.shrink) {
        const s = Math.max(0.01, 1 - t);
        pt.mesh.scale.set(s, s, s);
      }
      pt.mat.opacity = (1 - t) * 0.95;
      if (t >= 1) {
        this.root.remove(pt.mesh);
        pt.mat.dispose();
        this.particles.splice(i, 1);
      }
    }

    // Gentle recurring celebration confetti after victory flag capture
    if (this.victoryActive) {
      this.confettiTimer += dt;
      if (this.confettiTimer >= 0.45) {
        this.confettiTimer = 0;
        const color = Math.random() > 0.45 ? 0xffd54f : this.victorySide === Side.Red ? 0xe53935 : 0x42a5f5;
        const rx = (Math.random() - 0.5) * 8;
        const rz = (Math.random() - 0.5) * 10;
        const mat = new MeshBasicMaterial({ color, transparent: true, opacity: 0.95, side: DoubleSide });
        const mesh = new Mesh(this.confettiGeo, mat);
        mesh.position.set(rx, 4.2, rz);
        this.root.add(mesh);
        this.particles.push({
          mesh,
          mat,
          vel: new Vector3((Math.random() - 0.5) * 0.8, -1.6 - Math.random() * 0.8, (Math.random() - 0.5) * 0.8),
          rotSpeed: new Vector3(Math.random() * 4, Math.random() * 4, Math.random() * 4),
          gravity: 0.4,
          age: 0,
          duration: 2.2,
          shrink: false
        });
      }
    }
  }

  private spawnRing(pos: Vector3, colorHex: number, maxScale: number, duration: number, startOpacity: number): void {
    const mat = new MeshBasicMaterial({
      color: colorHex,
      transparent: true,
      opacity: startOpacity,
      depthWrite: false
    });
    const mesh = new Mesh(this.ringGeo, mat);
    mesh.position.set(pos.x, pos.y + 0.04, pos.z);
    this.root.add(mesh);
    this.rings.push({ mesh, mat, age: 0, duration, maxScale, startOpacity });
  }

  private spawnRadialParticles(
    pos: Vector3,
    colorHex: number,
    count: number,
    speed: number,
    duration: number,
    shrink: boolean
  ): void {
    for (let i = 0; i < count; i++) {
      const ang = (i / count) * Math.PI * 2 + (Math.random() - 0.5) * 0.4;
      const spd = speed * (0.65 + Math.random() * 0.65);
      const mat = new MeshBasicMaterial({ color: colorHex, transparent: true, opacity: 0.95 });
      const mesh = new Mesh(this.debrisGeo, mat);
      mesh.position.set(pos.x, pos.y + 0.3, pos.z);
      this.root.add(mesh);
      this.particles.push({
        mesh,
        mat,
        vel: new Vector3(Math.cos(ang) * spd, 2.2 + Math.random() * 2.2, Math.sin(ang) * spd),
        rotSpeed: new Vector3(Math.random() * 8, Math.random() * 8, Math.random() * 8),
        gravity: 9.2,
        age: 0,
        duration: duration * (0.8 + Math.random() * 0.4),
        shrink
      });
    }
  }

  private spawnConfettiBurst(pos: Vector3, count: number): void {
    const palette = [0xffd54f, 0xe53935, 0xfff3c4, 0x42a5f5];
    for (let i = 0; i < count; i++) {
      const ang = Math.random() * Math.PI * 2;
      const spd = 1.4 + Math.random() * 3.2;
      const color = palette[i % palette.length];
      const mat = new MeshBasicMaterial({ color, transparent: true, opacity: 0.98, side: DoubleSide });
      const mesh = new Mesh(this.confettiGeo, mat);
      mesh.position.set(pos.x, pos.y + 1.2, pos.z);
      this.root.add(mesh);
      this.particles.push({
        mesh,
        mat,
        vel: new Vector3(Math.cos(ang) * spd, 3.2 + Math.random() * 2.8, Math.sin(ang) * spd),
        rotSpeed: new Vector3(Math.random() * 9, Math.random() * 9, Math.random() * 9),
        gravity: 4.5,
        age: 0,
        duration: 1.5 + Math.random() * 0.8,
        shrink: false
      });
    }
  }

  dispose(): void {
    this.clearAll();
    this.ringGeo.dispose();
    this.poleGeo.dispose();
    this.finialGeo.dispose();
    this.flagClothGeo.dispose();
    this.bombBodyGeo.dispose();
    this.bombCapGeo.dispose();
    this.fuseGeo.dispose();
    this.sparkGeo.dispose();
    this.mineBodyGeo.dispose();
    this.mineCapGeo.dispose();
    this.rivetGeo.dispose();
    this.debrisGeo.dispose();
    this.confettiGeo.dispose();
    this.fireballGeo.dispose();
    this.woodMat.dispose();
    this.goldMat.dispose();
    this.castIronMat.dispose();
    this.mineOliveMat.dispose();
    this.fuseMat.dispose();
    this.redFlagMat.dispose();
    this.blueFlagMat.dispose();
    this.sparkMat.dispose();
  }
}
