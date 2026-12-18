import * as THREE from 'three';
import { RoomEnvironment } from 'three/examples/jsm/environments/RoomEnvironment.js';
import { VertexAO } from './ao';

export type MeshMode = 'solid' | 'solid-wire' | 'wire' | 'none';
export interface MeshGroup { name: string; start: number; count: number }

/** Materials per GNM mesh group (skin uses the colour picked by the user). */
const MATERIALS: Record<string, THREE.MeshPhysicalMaterialParameters> = {
  skin: { color: 0x3a93d6, roughness: 0.62, clearcoat: 0.05, clearcoatRoughness: 0.7 },
  scleras: { color: 0xece8e2, roughness: 0.25, clearcoat: 1, clearcoatRoughness: 0.05 },
  // outer eye shell: wet sclera + transparent cornea (shows the iris and catches reflections)
  sclera_exteriors: { color: 0xf1ede8, roughness: 0.2, clearcoat: 1, clearcoatRoughness: 0.03 },
  corneas: { color: 0xffffff, roughness: 0.02, transmission: 1, thickness: 0.0005, ior: 1.376, clearcoat: 1,
             clearcoatRoughness: 0.0, specularIntensity: 1 },
  irises: { color: 0x4a3425, roughness: 0.4, clearcoat: 1, clearcoatRoughness: 0.05 },
  pupils: { color: 0x050505, roughness: 0.2, clearcoat: 1, clearcoatRoughness: 0.05 },
  eye_interiors: { color: 0x120909, roughness: 0.9 },
  // rest of the eyeball outside sclera/iris/pupil (the band between iris and sclera): same colour as the sclera
  eyes: { color: 0xece8e2, roughness: 0.25, clearcoat: 1, clearcoatRoughness: 0.05 },
  teeth: { color: 0xece3cf, roughness: 0.3, clearcoat: 0.4 },
  gums: { color: 0xb25b5b, roughness: 0.55, clearcoat: 0.3 },
  tongue: { color: 0xbd6363, roughness: 0.5, clearcoat: 0.25 },
  mouth_sock: { color: 0x3a1818, roughness: 0.85 },
};

/** float16 -> float32 lookup table (65,536 entries), to decode the mesh without relying on Float16Array. */
const F16 = (() => {
  const t = new Float32Array(65536);
  for (let h = 0; h < 65536; h++) {
    const s = h & 0x8000 ? -1 : 1;
    const e = (h >> 10) & 0x1f;
    const m = h & 0x3ff;
    t[h] = e === 0 ? s * 2 ** -14 * (m / 1024) : e === 31 ? (m ? NaN : s * Infinity) : s * 2 ** (e - 15) * (1 + m / 1024);
  }
  return t;
})();

/**
 * Draws the processed frame as the background and the GNM mesh on top, with a camera built from the intrinsics K
 * (OpenCV). The same canvas is the source for recording (captureStream).
 */
export class Renderer {
  readonly canvas: HTMLCanvasElement;
  private gl: THREE.WebGLRenderer;
  private bgScene = new THREE.Scene();
  private bgCam = new THREE.OrthographicCamera(0, 1, 0, 1, -1, 1);
  private bgTex: THREE.Texture | null = null;
  private bgMesh: THREE.Mesh;
  private scene = new THREE.Scene();
  private cam = new THREE.PerspectiveCamera();
  private geom = new THREE.BufferGeometry();
  private solid: THREE.Mesh;
  private wire: THREE.LineSegments;
  private materials: THREE.MeshPhysicalMaterial[] = [];
  private skin: THREE.MeshPhysicalMaterial;
  ao: VertexAO | null = null;
  private ptsScene = new THREE.Scene();
  private ptsGeom = new THREE.BufferGeometry();
  private pts: THREE.Points;
  private positions: Float32Array;
  private ptsPos: Float32Array;
  private w = 0;
  private h = 0;
  mirror = false;
  mode: MeshMode = 'solid-wire';
  showPoints = false;
  showVideo = true;
  /** Split comparison: fraction of the width (0..1) from which the mesh is drawn; null = full width. */
  split: number | null = null;
  last: Parameters<Renderer['draw']> | null = null;

  /** Clears the canvas (on stop). */
  clear() { this.last = null; this.gl.clear(); }

  /** Redraws the last frame (after changing materials while the video is paused). */
  redraw() { if (this.last) this.draw(...this.last); }

  constructor(canvas: HTMLCanvasElement, triangles: Uint32Array, numVertices: number, groups: MeshGroup[],
              edges: Uint32Array, aoMask: Uint8Array | null = null, numLandmarks = 729) {
    this.canvas = canvas;
    this.gl = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: false, preserveDrawingBuffer: false });
    this.gl.autoClear = false;
    this.gl.setClearColor(0x07080a, 1);
    this.gl.outputColorSpace = THREE.SRGBColorSpace;
    this.gl.toneMapping = THREE.ACESFilmicToneMapping;
    this.gl.toneMappingExposure = 0.95;

    // background: a rectangle in pixel coordinates (origin at the top-left corner); no tone mapping
    const bgGeom = new THREE.BufferGeometry();
    bgGeom.setAttribute('position', new THREE.BufferAttribute(new Float32Array(12), 3));
    bgGeom.setAttribute('uv', new THREE.BufferAttribute(new Float32Array([0, 0, 1, 0, 1, 1, 0, 1]), 2));
    bgGeom.setIndex([0, 2, 1, 0, 3, 2]);
    this.bgMesh = new THREE.Mesh(bgGeom, new THREE.MeshBasicMaterial({ side: THREE.DoubleSide, depthTest: false, toneMapped: false }));
    this.bgScene.add(this.bgMesh);

    // mesh: one material per group (skin, eyes, teeth, gums, tongue, mouth)
    this.positions = new Float32Array(numVertices * 3);
    const posAttr = new THREE.BufferAttribute(this.positions, 3).setUsage(THREE.DynamicDrawUsage);
    this.geom.setAttribute('position', posAttr);
    this.geom.setIndex(new THREE.BufferAttribute(triangles, 1));
    // pre-allocated normals: computeVertexNormals reuses the attribute (shared with the AO)
    this.geom.setAttribute('normal', new THREE.BufferAttribute(new Float32Array(numVertices * 3), 3).setUsage(THREE.DynamicDrawUsage));
    if (!groups.length) groups = [{ name: 'skin', start: 0, count: triangles.length }];
    groups.forEach((g, i) => {
      this.geom.addGroup(g.start, g.count, i);
      this.materials.push(new THREE.MeshPhysicalMaterial({
        ...(MATERIALS[g.name] ?? MATERIALS.skin), metalness: 0, side: THREE.DoubleSide,
        // push the surface slightly back so the grid drawn on top does not z-fight
        polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 1,
      }));
    });
    this.skin = this.materials[Math.max(0, groups.findIndex((g) => g.name === 'skin'))];
    if (aoMask && aoMask.length === numVertices) {
      this.ao = new VertexAO(this.geom, groups.map((g) => g.name), aoMask, numVertices);
      for (const m of this.materials) this.ao.patch(m);
      this.ao.reset(this.gl);
    }
    (window as unknown as { __mats: unknown }).__mats = Object.fromEntries(groups.map((g, i) => [g.name, this.materials[i]]));
    this.solid = new THREE.Mesh(this.geom, this.materials);
    // skin quad grid, sharing the mesh vertices
    const edgeGeom = new THREE.BufferGeometry();
    edgeGeom.setAttribute('position', posAttr);
    edgeGeom.setIndex(new THREE.BufferAttribute(edges, 1));
    this.wire = new THREE.LineSegments(edgeGeom, new THREE.LineBasicMaterial({
      color: 0x0b2f55, transparent: true, opacity: 0.55, toneMapped: false,
    }));
    // OpenCV (x right, y down, z forward) -> three.js (y up, z backward)
    for (const m of [this.solid, this.wire]) {
      m.scale.set(1, -1, -1);
      m.frustumCulled = false;
      this.scene.add(m);
    }

    // studio lighting: environment reflections + key, fill and rim lights
    const pmrem = new THREE.PMREMGenerator(this.gl);
    this.scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
    this.scene.environmentIntensity = 0.3;
    pmrem.dispose();
    const target = new THREE.Object3D();
    target.position.set(0, 0, -0.6);
    this.scene.add(target);
    const light = (color: number, intensity: number, x: number, y: number, z: number) => {
      const l = new THREE.DirectionalLight(color, intensity);
      l.position.set(x, y, -0.6 + z);
      l.target = target;
      this.scene.add(l);
    };
    light(0xfff4e8, 2.0, -0.6, 0.7, 0.6);   // key, top left
    light(0xe8f0ff, 0.35, 0.8, -0.1, 0.4);    // fill
    light(0xffffff, 1.2, 0.3, 0.8, -1.0);   // rim, from behind
    this.scene.add(new THREE.HemisphereLight(0xffffff, 0x202530, 0.15));

    // 2D landmarks
    this.ptsPos = new Float32Array(numLandmarks * 3);
    this.ptsGeom.setAttribute('position', new THREE.BufferAttribute(this.ptsPos, 3).setUsage(THREE.DynamicDrawUsage));
    this.pts = new THREE.Points(this.ptsGeom, new THREE.PointsMaterial({ color: 0x3ccf8e, size: 2.5, sizeAttenuation: false, toneMapped: false }));
    this.pts.frustumCulled = false;
    this.ptsScene.add(this.pts);
  }

  setOpacity(o: number) {
    for (const m of this.materials) {
      const transparent = o < 0.999;
      if (m.transparent !== transparent) { m.transparent = transparent; m.needsUpdate = true; }
      m.opacity = o;
    }
    this.wireOpacity = o;
  }

  private wireOpacity = 1;

  setSkinColor(hex: string) {
    this.skin.color.set(hex);
  }

  /** Sizes the canvas to the frame, filling the stage without distortion. */
  fit(frameW: number, frameH: number, box: DOMRect) {
    const dpr = window.devicePixelRatio || 1;
    const s = Math.min(box.width / frameW, box.height / frameH);
    const cssW = Math.max(1, Math.floor(frameW * s));
    const cssH = Math.max(1, Math.floor(frameH * s));
    // supersampling: draw at least 2x the display resolution (capped at 2560 px on the longest side),
    // and never below the frame size (recording uses the internal size)
    const limit = 2560 / Math.max(frameW, frameH);
    const pxScale = Math.min(Math.max(s * Math.max(dpr, 2), 1), Math.max(limit, 1));
    this.gl.setPixelRatio(1);
    this.gl.setSize(Math.round(frameW * pxScale), Math.round(frameH * pxScale), false);
    this.canvas.style.width = `${cssW}px`;
    this.canvas.style.height = `${cssH}px`;
  }

  private setFrameSize(w: number, h: number) {
    if (w === this.w && h === this.h) return;
    this.w = w; this.h = h;
    const p = this.bgMesh.geometry.getAttribute('position') as THREE.BufferAttribute;
    p.array.set([0, 0, 0, w, 0, 0, w, h, 0, 0, h, 0]);
    p.needsUpdate = true;
  }

  private setCameras(K: number[][]) {
    const w = this.w, h = this.h;
    const n = 0.01, f = 10;
    const [fx, cx, fy, cy] = [K[0][0], K[0][2], K[1][1], K[1][2]];
    // Mirroring is done on the object (scale x = -1), not in the projection: three.js then fixes the triangle
    // winding and normals keep pointing outwards. Only the optical centre is reflected here.
    const cxm = this.mirror ? w - cx : cx;
    const P = new THREE.Matrix4().set(
      2 * fx / w, 0, 1 - 2 * cxm / w, 0,
      0, 2 * fy / h, 2 * cy / h - 1, 0,
      0, 0, -(f + n) / (f - n), -2 * f * n / (f - n),
      0, 0, -1, 0,
    );
    this.cam.projectionMatrix.copy(P);
    this.cam.projectionMatrixInverse.copy(P).invert();
    // orthographic camera in pixels (y down); mirrored if needed
    const o = this.bgCam;
    if (this.mirror) { o.left = w; o.right = 0; } else { o.left = 0; o.right = w; }
    o.top = 0; o.bottom = h;
    o.updateProjectionMatrix();
  }

  /** Draws a frame. Without `mesh`, only the video. */
  draw(frame: ImageBitmap | HTMLVideoElement | HTMLCanvasElement, frameW: number, frameH: number, K: number[][] | null,
       mesh: { vertices: Uint16Array; t: number[]; landmarks: Uint16Array } | null) {
    this.last = [frame, frameW, frameH, K, mesh];
    this.setFrameSize(frameW, frameH);
    if (!this.bgTex || this.bgTex.image !== frame) {
      this.bgTex?.dispose();
      this.bgTex = frame instanceof HTMLVideoElement ? new THREE.VideoTexture(frame) : new THREE.Texture(frame as ImageBitmap);
      this.bgTex.colorSpace = THREE.SRGBColorSpace;
      this.bgTex.flipY = false;
      this.bgTex.minFilter = THREE.LinearFilter;
      this.bgTex.generateMipmaps = false;
      (this.bgMesh.material as THREE.MeshBasicMaterial).map = this.bgTex;
      (this.bgMesh.material as THREE.MeshBasicMaterial).needsUpdate = true;
    }
    this.bgTex.needsUpdate = true;
    this.setCameras(K ?? [[frameW, 0, frameW / 2], [0, frameW, frameH / 2], [0, 0, 1]]);

    this.gl.clear();
    if (this.showVideo) this.gl.render(this.bgScene, this.bgCam);
    if (mesh && K) {
      const W = this.canvas.width, H = this.canvas.height;
      if (this.split !== null) {
        const x = Math.round(Math.min(Math.max(this.split, 0), 1) * W);
        this.gl.setScissor(x, 0, W - x, H);
        this.gl.setScissorTest(true);
      }
      if (this.mode !== 'none') {
        const pos = this.positions;
        const v = mesh.vertices;
        for (let i = 0; i < v.length; i++) pos[i] = F16[v[i]];
        (this.geom.getAttribute('position') as THREE.BufferAttribute).needsUpdate = true;
        const solid = this.mode === 'solid' || this.mode === 'solid-wire';
        if (solid) {
          this.geom.computeVertexNormals();
          this.ao?.update(this.gl);
        }
        const sx = this.mirror ? -1 : 1;
        for (const m of [this.solid, this.wire]) {
          m.scale.set(sx, -1, -1);
          m.position.set(sx * mesh.t[0], -mesh.t[1], -mesh.t[2]);
        }
        this.solid.visible = solid;
        this.wire.visible = this.mode === 'wire' || this.mode === 'solid-wire';
        const wm = this.wire.material as THREE.LineBasicMaterial;
        wm.color.set(this.mode === 'solid-wire' ? 0x0b2f55 : 0x7fd3ff);
        wm.opacity = (this.mode === 'solid-wire' ? 0.55 : 0.85) * this.wireOpacity;
        this.gl.clearDepth();
        this.gl.render(this.scene, this.cam);
      }
      if (this.showPoints) {
        const l = mesh.landmarks;
        for (let i = 0, j = 0; i < l.length; i += 2, j += 3) {
          this.ptsPos[j] = F16[l[i]]; this.ptsPos[j + 1] = F16[l[i + 1]]; this.ptsPos[j + 2] = 0;
        }
        (this.ptsGeom.getAttribute('position') as THREE.BufferAttribute).needsUpdate = true;
        this.gl.render(this.ptsScene, this.bgCam);
      }
      this.gl.setScissorTest(false);
    }
  }
}
