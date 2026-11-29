// The 3D table's pieces as procedural Three.js, compiled by three-live
// (scripts/build-pieces.mjs) into one GLB of named meshes. Geometry only: the table colors
// every piece from the palette at run time. Units are card widths; each piece lies flat,
// +y up, centred on the y axis with its base at y = 0. A card's top edge faces -z.

// Chips: a poker chip whose top ring frames a recessed well, where its gem sits.
export const CHIP_RADIUS = 0.36;
export const CHIP_HEIGHT = 0.11;
// Cards: the unit of the table's layout is one card width.
export const CARD_WIDTH = 1;
export const CARD_HEIGHT = 1.4;
const WELL_DEPTH = 0.014;

// Every mesh name the table reads, in the game's color order for the gems.
export const PIECE_NAMES = [
  "chip-body", "chip-inlay",
  "gem-white", "gem-blue", "gem-green", "gem-red", "gem-black", "gem-gold",
  "card", "noble",
];

export function buildPieces(THREE) {
  const scene = new THREE.Scene();
  const add = (name, geometry) => {
    const mesh = new THREE.Mesh(geometry, new THREE.MeshStandardMaterial({ name, color: 0xffffff }));
    mesh.name = name;
    scene.add(mesh);
  };
  add("chip-body", chipBody(THREE));
  add("chip-inlay", chipInlay(THREE));
  // Each gem has its own cut, so a gem reads by shape as well as hue.
  add("gem-white", roundBrilliant(THREE));
  add("gem-blue", cutStone(THREE, pear(THREE), { lift: 0.05, size: 0.05, segments: 1 }));
  add("gem-green", cutStone(THREE, chamferedRect(THREE, 0.15, 0.1, 0.05), { lift: 0.045, size: 0.05, segments: 2 }));
  add("gem-red", cutStone(THREE, trillion(THREE, 0.15), { lift: 0.05, size: 0.05, segments: 1 }));
  add("gem-black", cutStone(THREE, polygon(THREE, 6, 0.15, Math.PI / 6), { lift: 0.06, size: 0.06, segments: 3 }));
  add("gem-gold", cutStone(THREE, star(THREE, 5, 0.165, 0.075), { lift: 0.03, size: 0.03, segments: 1 }));
  add("card", slab(THREE, roundedRect(THREE, CARD_WIDTH, CARD_HEIGHT, 0.06), 0.008, 0.003));
  add("noble", slab(THREE, roundedRect(THREE, 1, 1, 0.08), 0.03, 0.012));
  return scene;
}

// A lathed chip: a rounded rim, a flat top ring and a shallow well.
function chipBody(THREE) {
  const r = CHIP_RADIUS;
  const h = CHIP_HEIGHT;
  const e = 0.018;
  const profile = [
    [0, 0], [r - e, 0], [r - e * 0.3, e * 0.3], [r, e],
    [r, h - e], [r - e * 0.3, h - e * 0.3], [r - e, h],
    [r * 0.8, h], [r * 0.77, h - WELL_DEPTH * 0.5], [r * 0.7, h - WELL_DEPTH], [0, h - WELL_DEPTH],
  ].map(([x, y]) => new THREE.Vector2(x, y));
  return new THREE.LatheGeometry(profile, 48);
}

// Six edge spots: a thin shell just proud of the rim, cut to six arcs.
function chipInlay(THREE) {
  const r = CHIP_RADIUS;
  const h = CHIP_HEIGHT;
  const mesh = (geometry) => new THREE.Mesh(geometry, new THREE.MeshStandardMaterial());
  const shell = THREE.CSG.subtract(
    mesh(new THREE.CylinderGeometry(r + 0.004, r + 0.004, h * 0.62, 48)),
    mesh(new THREE.CylinderGeometry(r - 0.02, r - 0.02, h, 48)),
  );
  let spots = null;
  for (let k = 0; k < 6; k += 1) {
    const box = mesh(new THREE.BoxGeometry(0.2, h, 0.11));
    const angle = (k * Math.PI) / 3;
    box.position.set(Math.cos(angle) * r, 0, Math.sin(angle) * r);
    box.rotation.set(0, -angle, 0);
    box.updateMatrix();
    spots = spots === null ? box : THREE.CSG.union(spots, box);
  }
  const geometry = THREE.CSG.intersect(shell, spots).geometry;
  geometry.translate(0, h / 2, 0);
  return geometry;
}

// A round brilliant's crown over a short pavilion, lathed in twelve facets.
function roundBrilliant(THREE) {
  const profile = [[0, -0.03], [0.2, 0], [0.2, 0.012], [0.13, 0.075], [0, 0.075]]
    .map(([x, y]) => new THREE.Vector2(x, y));
  const geometry = new THREE.LatheGeometry(profile, 12);
  geometry.translate(0, 0.03, 0);
  return geometry;
}

// A stone cut from an outline: extruded with a bevel that forms its facets, laid flat.
function cutStone(THREE, shape, { lift, size, segments }) {
  const geometry = new THREE.ExtrudeGeometry(shape, {
    depth: 0.01, bevelEnabled: true, bevelThickness: lift, bevelSize: size, bevelSegments: segments, curveSegments: 10,
  });
  geometry.rotateX(-Math.PI / 2);
  geometry.translate(0, lift, 0);
  return geometry;
}

// A thin rounded slab (card or tile) laid flat.
function slab(THREE, shape, depth, bevel) {
  const geometry = new THREE.ExtrudeGeometry(shape, {
    depth, bevelEnabled: true, bevelThickness: bevel, bevelSize: bevel, bevelSegments: 1, curveSegments: 5,
  });
  geometry.rotateX(-Math.PI / 2);
  geometry.translate(0, bevel, 0);
  return geometry;
}

function roundedRect(THREE, width, height, radius) {
  const x = width / 2 - radius;
  const y = height / 2 - radius;
  const shape = new THREE.Shape();
  shape.moveTo(-x, -height / 2);
  shape.lineTo(x, -height / 2);
  shape.absarc(x, -y, radius, -Math.PI / 2, 0, false);
  shape.lineTo(width / 2, y);
  shape.absarc(x, y, radius, 0, Math.PI / 2, false);
  shape.lineTo(-x, height / 2);
  shape.absarc(-x, y, radius, Math.PI / 2, Math.PI, false);
  shape.lineTo(-width / 2, -y);
  shape.absarc(-x, -y, radius, Math.PI, Math.PI * 1.5, false);
  return shape;
}

function pear(THREE) {
  const shape = new THREE.Shape();
  shape.moveTo(0, 0.17);
  shape.bezierCurveTo(0.06, 0.11, 0.12, 0.04, 0.12, -0.04);
  shape.absarc(0, -0.04, 0.12, 0, -Math.PI, true);
  shape.bezierCurveTo(-0.12, 0.04, -0.06, 0.11, 0, 0.17);
  return shape;
}

function chamferedRect(THREE, halfWidth, halfHeight, chamfer) {
  return polygonFrom(THREE, [
    [-halfWidth + chamfer, -halfHeight], [halfWidth - chamfer, -halfHeight], [halfWidth, -halfHeight + chamfer],
    [halfWidth, halfHeight - chamfer], [halfWidth - chamfer, halfHeight], [-halfWidth + chamfer, halfHeight],
    [-halfWidth, halfHeight - chamfer], [-halfWidth, -halfHeight + chamfer],
  ]);
}

// A triangle with gently bowed sides, pointing away from the viewer.
function trillion(THREE, radius) {
  const corners = [0, 1, 2].map((k) => {
    const angle = Math.PI / 2 + (k * 2 * Math.PI) / 3;
    return [Math.cos(angle) * radius, Math.sin(angle) * radius];
  });
  const shape = new THREE.Shape();
  shape.moveTo(...corners[0]);
  for (let k = 0; k < 3; k += 1) {
    const [ax, ay] = corners[k];
    const [bx, by] = corners[(k + 1) % 3];
    // Bow each side outward through a control point past its midpoint.
    shape.quadraticCurveTo((ax + bx) * 0.75, (ay + by) * 0.75, bx, by);
  }
  return shape;
}

function polygon(THREE, sides, radius, phase) {
  return polygonFrom(THREE, Array.from({ length: sides }, (_, k) => {
    const angle = phase + (k * 2 * Math.PI) / sides;
    return [Math.cos(angle) * radius, Math.sin(angle) * radius];
  }));
}

function star(THREE, points, outer, inner) {
  return polygonFrom(THREE, Array.from({ length: points * 2 }, (_, k) => {
    const angle = Math.PI / 2 + (k * Math.PI) / points;
    const radius = k % 2 === 0 ? outer : inner;
    return [Math.cos(angle) * radius, Math.sin(angle) * radius];
  }));
}

function polygonFrom(THREE, corners) {
  const shape = new THREE.Shape();
  shape.moveTo(...corners[0]);
  for (const corner of corners.slice(1)) shape.lineTo(...corner);
  shape.lineTo(...corners[0]);
  return shape;
}
