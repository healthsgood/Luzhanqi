import {
  BoxGeometry,
  BufferGeometry,
  CylinderGeometry,
  ExtrudeGeometry,
  Group,
  LatheGeometry,
  Mesh,
  MeshBasicMaterial,
  MeshPhysicalMaterial,
  MeshStandardMaterial,
  PlaneGeometry,
  Shape,
  Vector2
} from 'three';
import { BOARD_LAYOUT, getPaperHeightAt } from './boardLayout';
import { PaperBoardTextureSet, TableTextureSet } from './proceduralTextures';

export function buildWoodenTable(textures: TableTextureSet): Group {
  const group = new Group();
  group.name = 'WoodenTable';

  const { tableWidth, tableDepth, tableThickness } = BOARD_LAYOUT;

  const topMat = new MeshStandardMaterial({
    map: textures.map,
    normalMap: textures.normalMap,
    normalScale: new Vector2(1.25, 1.25),
    roughnessMap: textures.roughnessMap,
    roughness: 0.92,
    metalness: 0.01
  });

  // Main tabletop surface at y = 0
  const topGeo = new BoxGeometry(tableWidth, tableThickness, tableDepth);
  const topMesh = new Mesh(topGeo, topMat);
  topMesh.position.y = -tableThickness * 0.5;
  topMesh.receiveShadow = true;
  topMesh.castShadow = false;
  group.add(topMesh);

  // Weathered lighter oak/pine trim rail around tabletop edges
  const railMat = new MeshStandardMaterial({
    color: 0x7c5c36,
    roughness: 0.88,
    metalness: 0.02
  });

  const railThickness = 0.28;
  const railHeight = tableThickness + 0.08;

  const railFBGeo = new BoxGeometry(tableWidth + railThickness * 2, railHeight, railThickness);
  const northRail = new Mesh(railFBGeo, railMat);
  northRail.position.set(0, -railHeight * 0.5 + 0.03, -(tableDepth * 0.5 + railThickness * 0.5));
  northRail.receiveShadow = true;
  group.add(northRail);

  const southRail = new Mesh(railFBGeo, railMat);
  southRail.position.set(0, -railHeight * 0.5 + 0.03, tableDepth * 0.5 + railThickness * 0.5);
  southRail.receiveShadow = true;
  group.add(southRail);

  const railLRGeo = new BoxGeometry(railThickness, railHeight, tableDepth);
  const westRail = new Mesh(railLRGeo, railMat);
  westRail.position.set(-(tableWidth * 0.5 + railThickness * 0.5), -railHeight * 0.5 + 0.03, 0);
  westRail.receiveShadow = true;
  group.add(westRail);

  const eastRail = new Mesh(railLRGeo, railMat);
  eastRail.position.set(tableWidth * 0.5 + railThickness * 0.5, -railHeight * 0.5 + 0.03, 0);
  eastRail.receiveShadow = true;
  group.add(eastRail);

  // Grounded apron & sturdy dark table legs beneath
  const apronGeo = new BoxGeometry(tableWidth * 0.86, 1.5, tableDepth * 0.86);
  const apronMesh = new Mesh(apronGeo, railMat);
  apronMesh.position.y = -tableThickness - 0.75;
  group.add(apronMesh);

  return group;
}

export function buildFoldedPaperBoard(textures: PaperBoardTextureSet): Group {
  const group = new Group();
  group.name = 'FoldedPaperBoard';

  const { paperWidth, paperDepth } = BOARD_LAYOUT;
  const segX = 56;
  const segZ = 84;

  // Soft natural drop shadow directly on the dirt ground (no sharp artificial rectangle!)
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

export interface KeroseneLampHandle {
  group: Group;
  setGlow: (intensity: number) => void;
}

export function buildKeroseneLamp(): KeroseneLampHandle {
  const group = new Group();
  group.name = 'KeroseneLamp';

  // Aged brass / dark bronze base
  const brassMat = new MeshStandardMaterial({
    color: 0x8b6b3a,
    roughness: 0.36,
    metalness: 0.65
  });

  const basePts = [
    new Vector2(0.0, 0.0),
    new Vector2(0.72, 0.0),
    new Vector2(0.68, 0.14),
    new Vector2(0.55, 0.34),
    new Vector2(0.62, 0.56),
    new Vector2(0.46, 0.78),
    new Vector2(0.32, 0.88),
    new Vector2(0.32, 1.02),
    new Vector2(0.24, 1.08)
  ];
  const baseGeo = new LatheGeometry(basePts, 28);
  const baseMesh = new Mesh(baseGeo, brassMat);
  baseMesh.castShadow = true;
  baseMesh.receiveShadow = true;
  group.add(baseMesh);

  // Subtle brass collar ring
  const collarGeo = new CylinderGeometry(0.34, 0.36, 0.16, 24);
  const collarMesh = new Mesh(collarGeo, brassMat);
  collarMesh.position.y = 1.06;
  collarMesh.castShadow = true;
  group.add(collarMesh);

  // Warm flame core
  const flameMat = new MeshStandardMaterial({
    color: 0xffd27a,
    emissive: 0xff8c2b,
    emissiveIntensity: 0.0,
    roughness: 0.2,
    metalness: 0.0
  });
  const flameGeo = new CylinderGeometry(0.04, 0.11, 0.34, 16);
  const flameMesh = new Mesh(flameGeo, flameMat);
  flameMesh.position.y = 1.32;
  group.add(flameMesh);

  // Glass chimney
  const glassPts = [
    new Vector2(0.29, 1.08),
    new Vector2(0.44, 1.48),
    new Vector2(0.42, 1.88),
    new Vector2(0.24, 2.38),
    new Vector2(0.24, 2.75)
  ];
  const glassGeo = new LatheGeometry(glassPts, 28);
  const glassMat = new MeshPhysicalMaterial({
    color: 0xfff3dc,
    emissive: 0xff9a3c,
    emissiveIntensity: 0.0,
    roughness: 0.14,
    metalness: 0.0,
    transparent: true,
    opacity: 0.34,
    depthWrite: false
  });
  const glassMesh = new Mesh(glassGeo, glassMat);
  group.add(glassMesh);

  return {
    group,
    setGlow: (intensity: number) => {
      flameMat.emissiveIntensity = intensity * 1.4;
      glassMat.emissiveIntensity = intensity * 0.35;
      glassMat.opacity = 0.28 + Math.min(0.22, intensity * 0.08);
    }
  };
}

export function buildCurvedCourtyardSweep(): BufferGeometry {
  // Seamless L-shaped photography studio cyclorama sweep aligned to the real dirt/wall horizon:
  // - Bottom section (v: 0.00 -> 0.24): flat horizontal courtyard dirt ground at y = 0
  // - Middle section (v: 0.24 -> 0.30): tight smooth curve right at the ground-wall seam (radius = 2.8)
  // - Upper section  (v: 0.30 -> 1.00): 100% straight vertical wall so broom, door, jars & bricks never bend!
  const width = 54;
  const segX = 16;
  const segV = 56;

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
    const v = uv.getY(i); // 0 = bottom of photo (ground), 1 = top of photo (sky/roof)

    let y = 0;
    let z = 0;

    if (v <= 0.24) {
      // Flat horizontal dirt ground plane right under the paper board
      const t = v / 0.24;
      y = 0;
      z = flatStartZ + (flatEndZ - flatStartZ) * t;
    } else if (v <= 0.30) {
      // Tight, subtle 90° curve tucked cleanly at the real wall-to-ground base
      const t = (v - 0.24) / 0.06;
      const angle = -Math.PI * 0.5 + t * (Math.PI * 0.5);
      z = curveCenterZ - Math.cos(angle) * curveRadius;
      y = curveCenterY + Math.sin(angle) * curveRadius;
    } else {
      // Perfectly straight vertical backdrop wall (zero distortion on broom/door/wall!)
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
