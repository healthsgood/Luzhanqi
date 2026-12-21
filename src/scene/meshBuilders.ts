import {
  BoxGeometry,
  BufferGeometry,
  ExtrudeGeometry,
  Group,
  Mesh,
  MeshBasicMaterial,
  MeshStandardMaterial,
  PlaneGeometry,
  Shape,
  Vector2
} from 'three';
import { BOARD_LAYOUT, getPaperHeightAt } from './boardLayout';
import { PaperBoardTextureSet } from './proceduralTextures';

export function buildFoldedPaperBoard(textures: PaperBoardTextureSet): Group {
  const group = new Group();
  group.name = 'FoldedPaperBoard';

  const { paperWidth, paperDepth } = BOARD_LAYOUT;
  const segX = 40;
  const segZ = 60;

  // Soft natural drop shadow directly on the dirt ground using the paper's frayed alpha silhouette
  const shadowGeo = new PlaneGeometry(paperWidth + 0.04, paperDepth + 0.04);
  shadowGeo.rotateX(-Math.PI / 2);
  const shadowMat = new MeshBasicMaterial({
    color: 0x000000,
    map: textures.map,
    transparent: true,
    opacity: 0.24,
    depthWrite: false
  });
  const shadowMesh = new Mesh(shadowGeo, shadowMat);
  shadowMesh.position.set(0.05, 0.004, 0.07);
  group.add(shadowMesh);

  // Single authentic worn/frayed paper sheet with irregular organic alpha edges
  const geo = new PlaneGeometry(paperWidth, paperDepth, segX, segZ);
  geo.rotateX(-Math.PI / 2);

  const pos = geo.attributes.position;
  for (let i = 0; i < pos.count; i++) {
    const x = pos.getX(i);
    const z = pos.getZ(i);
    pos.setY(i, getPaperHeightAt(x, z));
  }
  geo.computeVertexNormals();

  const paperMat = new MeshStandardMaterial({
    map: textures.map,
    normalMap: textures.normalMap,
    normalScale: new Vector2(0.85, 0.85),
    roughnessMap: textures.roughnessMap,
    roughness: 0.96,
    metalness: 0.0,
    alphaTest: 0.45,
    transparent: false
  });

  const sheet = new Mesh(geo, paperMat);
  sheet.receiveShadow = true;
  sheet.castShadow = false;
  group.add(sheet);

  return group;
}

export function buildCurvedCourtyardSweep(): BufferGeometry {
  // Seamless L-shaped photography studio cyclorama sweep aligned to the real dirt/wall horizon:
  // - Bottom section (v: 0.00 -> 0.24): flat horizontal courtyard dirt ground at y = 0
  // - Middle section (v: 0.24 -> 0.30): tight smooth curve right at the ground-wall seam (radius = 2.6)
  // - Upper section  (v: 0.30 -> 1.00): 100% straight vertical wall so broom, door, jars & bricks never bend
  const width = 54;
  const segX = 8;
  const segV = 40;

  const flatEndZ = -10.5;
  const flatStartZ = 14.5;
  const curveRadius = 2.6;
  const wallTopY = 26.5;
  const curveCenterZ = flatEndZ;
  const curveCenterY = curveRadius;
  const wallZ = flatEndZ - curveRadius;

  const geo = new PlaneGeometry(width, 1, segX, segV);
  const pos = geo.attributes.position;
  const uv = geo.attributes.uv;

  for (let i = 0; i < pos.count; i++) {
    const x = pos.getX(i);
    const v = uv.getY(i);

    let y = 0;
    let z = 0;

    if (v <= 0.24) {
      const t = v / 0.24;
      y = 0;
      z = flatStartZ + (flatEndZ - flatStartZ) * t;
    } else if (v <= 0.30) {
      const t = (v - 0.24) / 0.06;
      const angle = -Math.PI * 0.5 + t * (Math.PI * 0.5);
      z = curveCenterZ - Math.cos(angle) * curveRadius;
      y = curveCenterY + Math.sin(angle) * curveRadius;
    } else {
      const t = (v - 0.30) / 0.70;
      z = wallZ;
      y = curveCenterY + (wallTopY - curveCenterY) * t;
    }

    pos.setXYZ(i, x, y, z);
  }

  geo.computeVertexNormals();
  return geo;
}

export function createChamferedPieceBodyGeometry(): BufferGeometry {
  const { pieceWidth, pieceDepth, pieceHeight } = BOARD_LAYOUT;
  const bevel = 0.032;
  const innerW = pieceWidth - bevel * 2;
  const innerD = pieceDepth - bevel * 2;
  const cornerR = 0.06;

  const shape = new Shape();
  const hw = innerW * 0.5;
  const hd = innerD * 0.5;

  shape.moveTo(-hw + cornerR, -hd);
  shape.lineTo(hw - cornerR, -hd);
  shape.quadraticCurveTo(hw, -hd, hw, -hd + cornerR);
  shape.lineTo(hw, hd - cornerR);
  shape.quadraticCurveTo(hw, hd, hw - cornerR, hd);
  shape.lineTo(-hw + cornerR, hd);
  shape.quadraticCurveTo(-hw, hd, -hw, hd - cornerR);
  shape.lineTo(-hw, -hd + cornerR);
  shape.quadraticCurveTo(-hw, -hd, -hw + cornerR, -hd);

  const depth = Math.max(0.04, pieceHeight - bevel * 2);
  const geo = new ExtrudeGeometry(shape, {
    depth,
    bevelEnabled: true,
    bevelSegments: 2,
    steps: 1,
    bevelSize: bevel,
    bevelThickness: bevel
  });

  geo.rotateX(-Math.PI / 2);
  geo.translate(0, -depth * 0.5, 0);
  geo.computeVertexNormals();
  return geo;
}

export function createSharedPiecePlateGeometry(): PlaneGeometry {
  const plateW = BOARD_LAYOUT.pieceWidth - 0.1;
  const plateD = BOARD_LAYOUT.pieceDepth - 0.1;
  return new PlaneGeometry(plateW, plateD);
}

export function createSharedHitboxGeometry(): BoxGeometry {
  return new BoxGeometry(
    BOARD_LAYOUT.hitboxWidth,
    BOARD_LAYOUT.hitboxHeight,
    BOARD_LAYOUT.hitboxDepth
  );
}
