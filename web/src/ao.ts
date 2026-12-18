import * as THREE from 'three';

/**
 * Per-vertex ambient occlusion, computed progressively on the GPU.
 *
 * Every frame: renders the mesh depth (object space) from K random directions, with orthographic cameras centred on
 * the region of interest (mouth + eyes). Then a points pass (one point = one vertex = one texel of the AO texture)
 * tests, for each direction, whether the vertex is visible from it, weighted by cos(normal, dir).
 * The result is accumulated with exponential decay (num, den), so it follows the deforming mesh (mouth opening,
 * blinks) within a few frames. AO = num / den.
 */
const K = 8;
const DEPTH_RES = 512;

export class VertexAO {
  readonly size: THREE.Vector2;
  /** Uniforms shared with the mesh materials. */
  readonly uniforms = {
    uAOTex: { value: null as THREE.Texture | null },
    uAOSize: { value: new THREE.Vector2() },
    uAOStrength: { value: 1.0 },
  };
  enabled = true;
  decay = 0.88;

  private depthTargets: THREE.WebGLRenderTarget[] = [];
  private depthCams: THREE.OrthographicCamera[] = [];
  private depthScene = new THREE.Scene();
  private accum: [THREE.WebGLRenderTarget, THREE.WebGLRenderTarget];
  private flip = 0;
  private pointsScene = new THREE.Scene();
  private pointsCam = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
  private pointsMat: THREE.ShaderMaterial;
  private maskIdx: Uint32Array;
  private positions: Float32Array;

  constructor(geom: THREE.BufferGeometry, groupNames: string[], mask: Uint8Array, numVertices: number) {
    const w = 256;
    const h = Math.ceil(numVertices / w);
    this.size = new THREE.Vector2(w, h);
    this.uniforms.uAOSize.value.copy(this.size);
    this.positions = geom.getAttribute('position').array as Float32Array;
    this.maskIdx = Uint32Array.from([...mask.keys()].filter((i) => mask[i]));

    // per-vertex index and mask, used by the materials and by the points pass
    geom.setAttribute('aIdx', new THREE.BufferAttribute(Float32Array.from({ length: numVertices }, (_, i) => i), 1));
    geom.setAttribute('aAOMask', new THREE.BufferAttribute(Float32Array.from(mask), 1));

    // depth scene: same geometry, without the cornea (transparent, it must not shadow the iris)
    const depthMats = groupNames.map((n) => new THREE.MeshBasicMaterial({
      colorWrite: false, side: THREE.DoubleSide, visible: n !== 'corneas',
    }));
    const depthMesh = new THREE.Mesh(geom, depthMats);
    depthMesh.frustumCulled = false;
    this.depthScene.add(depthMesh);
    for (let i = 0; i < K; i++) {
      const rt = new THREE.WebGLRenderTarget(DEPTH_RES, DEPTH_RES, { depthBuffer: true });
      rt.depthTexture = new THREE.DepthTexture(DEPTH_RES, DEPTH_RES, THREE.UnsignedIntType);
      rt.depthTexture.minFilter = rt.depthTexture.magFilter = THREE.NearestFilter;
      this.depthTargets.push(rt);
      this.depthCams.push(new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1));
    }

    // accumulator (ping-pong): R = weighted visibility sum, G = sum of weights
    const mk = () => new THREE.WebGLRenderTarget(w, h, {
      type: THREE.HalfFloatType, format: THREE.RGBAFormat, depthBuffer: false,
      minFilter: THREE.NearestFilter, magFilter: THREE.NearestFilter,
    });
    this.accum = [mk(), mk()];

    // points pass: one point per vertex
    const pg = new THREE.BufferGeometry();
    pg.setAttribute('position', geom.getAttribute('position'));
    pg.setAttribute('normal', geom.getAttribute('normal'));
    pg.setAttribute('aIdx', geom.getAttribute('aIdx'));
    this.pointsMat = new THREE.ShaderMaterial({
      glslVersion: THREE.GLSL3,
      depthTest: false, depthWrite: false, blending: THREE.NoBlending,
      uniforms: {
        uSize: { value: this.size },
        uDepth: { value: this.depthTargets.map((t) => t.depthTexture) },
        uVP: { value: Array.from({ length: K }, () => new THREE.Matrix4()) },
        uDir: { value: Array.from({ length: K }, () => new THREE.Vector3()) },
        uPrev: { value: null },
        uDecay: { value: this.decay },
        uBias: { value: 0.001 },
        uOffset: { value: 0.0006 },
      },
      vertexShader: /* glsl */ `
        in float aIdx;
        uniform vec2 uSize;
        out vec3 vPos;
        out vec3 vNrm;
        void main() {
          vec2 px = vec2(mod(aIdx, uSize.x), floor(aIdx / uSize.x));
          gl_Position = vec4((px + 0.5) / uSize * 2.0 - 1.0, 0.0, 1.0);
          gl_PointSize = 1.0;
          vPos = position;
          vNrm = normal;
        }`,
      fragmentShader: /* glsl */ `
        precision highp float;
        uniform sampler2D uDepth[ ${K} ];
        uniform mat4 uVP[ ${K} ];
        uniform vec3 uDir[ ${K} ];
        uniform sampler2D uPrev;
        uniform float uDecay;
        uniform float uBias;
        uniform float uOffset;
        in vec3 vPos;
        in vec3 vNrm;
        out vec4 outColor;
        void main() {
          vec4 prev = texelFetch(uPrev, ivec2(gl_FragCoord.xy), 0);
          vec3 n = normalize(vNrm);
          vec3 p = vPos + n * uOffset;
          float num = 0.0;
          float den = 0.0;
          #pragma unroll_loop_start
          for ( int i = 0; i < ${K}; i ++ ) {
            {
              float w = max(dot(n, uDir[ i ]), 0.0);
              if (w > 0.0) {
                vec4 c = uVP[ i ] * vec4(p, 1.0);
                vec3 q = c.xyz / c.w * 0.5 + 0.5;
                float vis = 1.0;
                if (all(greaterThan(q.xy, vec2(0.0))) && all(lessThan(q.xy, vec2(1.0)))) {
                  float d = texture(uDepth[ i ], q.xy).r;
                  vis = q.z <= d + uBias ? 1.0 : 0.0;
                }
                num += w * vis;
                den += w;
              }
            }
          }
          #pragma unroll_loop_end
          outColor = vec4(prev.r * uDecay + num, prev.g * uDecay + den, 0.0, 1.0);
        }`,
    });
    const pts = new THREE.Points(pg, this.pointsMat);
    pts.frustumCulled = false;
    this.pointsScene.add(pts);
  }

  /** Restarts the accumulation (e.g. on a new person or when tracking is lost). */
  reset(gl: THREE.WebGLRenderer) {
    const prevTarget = gl.getRenderTarget();
    const prevColor = new THREE.Color();
    gl.getClearColor(prevColor);
    const prevAlpha = gl.getClearAlpha();
    gl.setClearColor(0x000000, 0);
    for (const t of this.accum) { gl.setRenderTarget(t); gl.clear(true, false, false); }
    gl.setRenderTarget(prevTarget);
    gl.setClearColor(prevColor, prevAlpha);
  }

  /** One accumulation step with the current positions/normals (already updated in the geometry). */
  update(gl: THREE.WebGLRenderer) {
    if (!this.enabled || !this.maskIdx.length) return;
    // bounding sphere of the region of interest (mouth + eyes), in object space
    const P = this.positions;
    let cx = 0, cy = 0, cz = 0;
    for (const i of this.maskIdx) { cx += P[3 * i]; cy += P[3 * i + 1]; cz += P[3 * i + 2]; }
    const n = this.maskIdx.length;
    cx /= n; cy /= n; cz /= n;
    let r2 = 0;
    for (const i of this.maskIdx) {
      const dx = P[3 * i] - cx, dy = P[3 * i + 1] - cy, dz = P[3 * i + 2] - cz;
      r2 = Math.max(r2, dx * dx + dy * dy + dz * dz);
    }
    const R = Math.sqrt(r2) * 1.25 + 0.01;
    const center = new THREE.Vector3(cx, cy, cz);

    const prevTarget = gl.getRenderTarget();
    const prevAutoClear = gl.autoClear;
    gl.autoClear = false;
    const u = this.pointsMat.uniforms;
    const dir = new THREE.Vector3();
    for (let k = 0; k < K; k++) {
      // uniform direction on the sphere
      const z = Math.random() * 2 - 1, a = Math.random() * Math.PI * 2, s = Math.sqrt(1 - z * z);
      dir.set(s * Math.cos(a), s * Math.sin(a), z);
      const cam = this.depthCams[k];
      cam.left = -R; cam.right = R; cam.top = R; cam.bottom = -R; cam.near = 0; cam.far = 4 * R;
      cam.position.copy(center).addScaledVector(dir, 2 * R);
      cam.up.set(Math.abs(dir.y) > 0.9 ? 1 : 0, Math.abs(dir.y) > 0.9 ? 0 : 1, 0);
      cam.lookAt(center);
      cam.updateMatrixWorld();
      cam.updateProjectionMatrix();
      gl.setRenderTarget(this.depthTargets[k]);
      gl.clear(true, true, false);
      gl.render(this.depthScene, cam);
      (u.uVP.value as THREE.Matrix4[])[k].multiplyMatrices(cam.projectionMatrix, cam.matrixWorldInverse);
      (u.uDir.value as THREE.Vector3[])[k].copy(dir);
    }
    u.uBias.value = 0.0015 / (4 * R);
    u.uDecay.value = this.decay;
    const src = this.accum[this.flip], dst = this.accum[1 - this.flip];
    u.uPrev.value = src.texture;
    gl.setRenderTarget(dst);
    gl.render(this.pointsScene, this.pointsCam);
    this.flip = 1 - this.flip;
    this.uniforms.uAOTex.value = dst.texture;
    gl.setRenderTarget(prevTarget);
    gl.autoClear = prevAutoClear;
  }

  /** Injects the AO into a standard three.js material (dims diffuse light and reflections where occluded). */
  patch(material: THREE.Material) {
    const uniforms = this.uniforms;
    material.onBeforeCompile = (sh) => {
      Object.assign(sh.uniforms, uniforms);
      sh.vertexShader = sh.vertexShader
        .replace('#include <common>', `#include <common>
          attribute float aIdx;
          attribute float aAOMask;
          uniform sampler2D uAOTex;
          uniform vec2 uAOSize;
          uniform float uAOStrength;
          varying float vAO;`)
        .replace('#include <begin_vertex>', `#include <begin_vertex>
          {
            ivec2 px = ivec2(int(mod(aIdx, uAOSize.x)), int(floor(aIdx / uAOSize.x)));
            vec4 a = texelFetch(uAOTex, px, 0);
            float ao = a.g > 1e-3 ? clamp(a.r / a.g, 0.0, 1.0) : 1.0;
            // open surface = 1; remap the useful range for contrast without darkening lightly occluded areas
            ao = smoothstep(0.1, 0.95, ao);
            vAO = mix(1.0, ao, aAOMask * uAOStrength);
          }`);
      sh.fragmentShader = sh.fragmentShader
        .replace('#include <common>', '#include <common>\nvarying float vAO;')
        .replace('#include <aomap_fragment>', `#include <aomap_fragment>
          reflectedLight.indirectDiffuse *= vAO;
          reflectedLight.indirectSpecular *= vAO;
          reflectedLight.directDiffuse *= vAO;
          reflectedLight.directSpecular *= vAO;`);
    };
    material.customProgramCacheKey = () => 'vertex-ao';
    material.needsUpdate = true;
  }
}
