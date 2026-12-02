/**
 * NeuralOrb: Iris's identity - a spherical neural network of fine particles and cyan connections with holographic
 * rings and a soft glow. Every motion is driven by real signals: microphone RMS while listening, playback RMS while
 * speaking. Rendering is GPU-side (one shader per layer), capped at 60 fps, paused when the tab is hidden, and
 * damped for prefers-reduced-motion.
 */
import { useEffect, useRef } from "react";
import * as THREE from "three";
import type { IrisState } from "../types/protocol";

interface Props {
  state: IrisState;
  levels: React.MutableRefObject<{ mic: () => number; out: () => number }>;
}

interface Look { color: [number, number, number]; glow: number; spin: number; amp: number; inward: number; ring: number; bright: number }

const CYAN: [number, number, number] = [0.0, 0.85, 1.0];
const LOOKS: Record<IrisState, Look> = {
  OFFLINE: { color: [0.25, 0.36, 0.45], glow: 0.08, spin: 0.01, amp: 0.0, inward: 0, ring: 0.1, bright: 0.35 },
  INITIALIZING: { color: CYAN, glow: 0.3, spin: 0.12, amp: 0.02, inward: 0.4, ring: 0.35, bright: 0.65 },
  READY: { color: CYAN, glow: 0.45, spin: 0.05, amp: 0.025, inward: 0, ring: 0.45, bright: 0.85 },
  LISTENING: { color: [0.33, 0.91, 1.0], glow: 0.6, spin: 0.07, amp: 0.03, inward: 0, ring: 0.6, bright: 1.0 },
  PROCESSING: { color: CYAN, glow: 0.7, spin: 0.38, amp: 0.02, inward: 1, ring: 0.8, bright: 1.05 },
  SPEAKING: { color: [0.2, 0.9, 1.0], glow: 0.8, spin: 0.1, amp: 0.03, inward: 0, ring: 0.7, bright: 1.15 },
  INTERRUPTED: { color: [0.55, 0.85, 1.0], glow: 0.5, spin: 0.05, amp: 0.01, inward: 0, ring: 0.4, bright: 0.9 },
  MUTED: { color: [0.32, 0.45, 0.55], glow: 0.18, spin: 0.03, amp: 0.008, inward: 0, ring: 0.2, bright: 0.5 },
  ERROR: { color: [1.0, 0.32, 0.41], glow: 0.35, spin: 0.03, amp: 0.01, inward: 0, ring: 0.25, bright: 0.7 },
};

const NOISE = /* glsl */ `
vec3 hash3(vec3 p){ p=vec3(dot(p,vec3(127.1,311.7,74.7)),dot(p,vec3(269.5,183.3,246.1)),dot(p,vec3(113.5,271.9,124.6)));
  return -1.0+2.0*fract(sin(p)*43758.5453123);}
float noise(vec3 p){ vec3 i=floor(p); vec3 f=fract(p); vec3 u=f*f*(3.0-2.0*f);
  return mix(mix(mix(dot(hash3(i),f),dot(hash3(i+vec3(1,0,0)),f-vec3(1,0,0)),u.x),
                 mix(dot(hash3(i+vec3(0,1,0)),f-vec3(0,1,0)),dot(hash3(i+vec3(1,1,0)),f-vec3(1,1,0)),u.x),u.y),
             mix(mix(dot(hash3(i+vec3(0,0,1)),f-vec3(0,0,1)),dot(hash3(i+vec3(1,0,1)),f-vec3(1,0,1)),u.x),
                 mix(dot(hash3(i+vec3(0,1,1)),f-vec3(0,1,1)),dot(hash3(i+vec3(1,1,1)),f-vec3(1,1,1)),u.x),u.y),u.z);}
`;

const DISPLACE = /* glsl */ `
uniform float uTime; uniform float uAmp; uniform float uMic; uniform float uOut; uniform float uInward;
vec3 displace(vec3 p){
  vec3 n = normalize(p);
  float organic = noise(p*1.6 + vec3(uTime*0.18)) * uAmp * 4.0;
  float listen = noise(p*3.2 + vec3(uTime*0.9)) * uMic * 0.55;
  float wave = sin(p.y*7.0 - uTime*7.0) * 0.5 + 0.5;
  float speak = (wave*0.75 + noise(p*2.4 + vec3(uTime*1.4))*0.5) * uOut * 0.42;
  float inward = -fract(uTime*0.35 + noise(p*2.0)*0.5) * uInward * 0.07;
  return p + n*(organic + listen + speak + inward);
}
`;

function fibonacciSphere(n: number, r: number, jitter: number, seed: number): Float32Array {
  const out = new Float32Array(n * 3);
  let s = seed;
  const rnd = () => ((s = (s * 16807) % 2147483647) / 2147483647);
  const golden = Math.PI * (3 - Math.sqrt(5));
  for (let i = 0; i < n; i++) {
    const y = 1 - (i / (n - 1)) * 2;
    const rad = Math.sqrt(1 - y * y);
    const th = golden * i;
    const rr = r * (1 + (rnd() - 0.5) * jitter);
    out[i * 3] = Math.cos(th) * rad * rr;
    out[i * 3 + 1] = y * rr;
    out[i * 3 + 2] = Math.sin(th) * rad * rr;
  }
  return out;
}

function neighbourEdges(pos: Float32Array, k: number, maxDist: number): Float32Array {
  const n = pos.length / 3;
  const seen = new Set<number>();
  const segs: number[] = [];
  for (let i = 0; i < n; i++) {
    const d: [number, number][] = [];
    for (let j = 0; j < n; j++) {
      if (i === j) continue;
      const dx = pos[i * 3] - pos[j * 3], dy = pos[i * 3 + 1] - pos[j * 3 + 1], dz = pos[i * 3 + 2] - pos[j * 3 + 2];
      d.push([dx * dx + dy * dy + dz * dz, j]);
    }
    d.sort((a, b) => a[0] - b[0]);
    for (let m = 0; m < k; m++) {
      const [dist, j] = d[m];
      if (dist > maxDist * maxDist) break;
      const key = i < j ? i * n + j : j * n + i;
      if (seen.has(key)) continue;
      seen.add(key);
      segs.push(pos[i * 3], pos[i * 3 + 1], pos[i * 3 + 2], pos[j * 3], pos[j * 3 + 1], pos[j * 3 + 2]);
    }
  }
  return new Float32Array(segs);
}

function glowTexture(): THREE.Texture {
  const c = document.createElement("canvas");
  c.width = c.height = 256;
  const g = c.getContext("2d")!;
  const grad = g.createRadialGradient(128, 128, 0, 128, 128, 128);
  grad.addColorStop(0, "rgba(255,255,255,0.55)");
  grad.addColorStop(0.25, "rgba(255,255,255,0.22)");
  grad.addColorStop(0.6, "rgba(255,255,255,0.05)");
  grad.addColorStop(1, "rgba(255,255,255,0)");
  g.fillStyle = grad;
  g.fillRect(0, 0, 256, 256);
  const t = new THREE.CanvasTexture(c);
  t.colorSpace = THREE.SRGBColorSpace;
  return t;
}

export function NeuralOrb({ state, levels }: Props) {
  const host = useRef<HTMLDivElement>(null);
  const stateRef = useRef(state);
  stateRef.current = state;

  useEffect(() => {
    const el = host.current!;
    const reduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, powerPreference: "high-performance" });
    let dpr = Math.min(window.devicePixelRatio || 1, 1.75);
    renderer.setPixelRatio(dpr);
    renderer.setClearColor(0x000000, 0);
    el.appendChild(renderer.domElement);
    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(36, 1, 0.1, 50);
    camera.position.set(0, 0, 4.4);

    const uniforms = {
      uTime: { value: 0 }, uAmp: { value: 0.02 }, uMic: { value: 0 }, uOut: { value: 0 }, uInward: { value: 0 },
      uColor: { value: new THREE.Color(...CYAN) }, uBright: { value: 1 }, uPixel: { value: dpr },
    };
    const group = new THREE.Group();
    scene.add(group);

    // nodes
    const nodePos = fibonacciSphere(620, 1, 0.12, 7);
    const sizes = new Float32Array(620).map((_, i) => 0.6 + ((i * 9301 + 49297) % 233280) / 233280 * 1.4);
    const nodeGeo = new THREE.BufferGeometry();
    nodeGeo.setAttribute("position", new THREE.BufferAttribute(nodePos, 3));
    nodeGeo.setAttribute("size", new THREE.BufferAttribute(sizes, 1));
    const nodeMat = new THREE.ShaderMaterial({
      uniforms, transparent: true, depthWrite: false, blending: THREE.AdditiveBlending,
      vertexShader: NOISE + DISPLACE + /* glsl */ `
        attribute float size; uniform float uPixel; varying float vDepth;
        void main(){ vec3 p = displace(position); vec4 mv = modelViewMatrix*vec4(p,1.0);
          vDepth = smoothstep(-5.6, -3.2, mv.z); gl_Position = projectionMatrix*mv;
          gl_PointSize = size * uPixel * (2.4 + uOut*3.0 + uMic*2.0) * (0.55 + vDepth*0.7); }`,
      fragmentShader: /* glsl */ `
        uniform vec3 uColor; uniform float uBright; varying float vDepth;
        void main(){ vec2 c = gl_PointCoord-0.5; float d = length(c); if(d>0.5) discard;
          float a = smoothstep(0.5, 0.0, d); gl_FragColor = vec4(mix(uColor, vec3(0.85,0.97,1.0), a*0.5) * uBright, a*(0.25+0.75*vDepth)); }`,
    });
    group.add(new THREE.Points(nodeGeo, nodeMat));

    // connections
    const edgeGeo = new THREE.BufferGeometry();
    edgeGeo.setAttribute("position", new THREE.BufferAttribute(neighbourEdges(nodePos, 3, 0.26), 3));
    const edgeMat = new THREE.ShaderMaterial({
      uniforms, transparent: true, depthWrite: false, blending: THREE.AdditiveBlending,
      vertexShader: NOISE + DISPLACE + /* glsl */ `
        varying float vDepth; void main(){ vec4 mv = modelViewMatrix*vec4(displace(position),1.0);
          vDepth = smoothstep(-5.6, -3.2, mv.z); gl_Position = projectionMatrix*mv; }`,
      fragmentShader: /* glsl */ `
        uniform vec3 uColor; uniform float uBright; uniform float uOut; varying float vDepth;
        void main(){ gl_FragColor = vec4(uColor*uBright, (0.05 + 0.16*vDepth) * (1.0 + uOut*1.5)); }`,
    });
    group.add(new THREE.LineSegments(edgeGeo, edgeMat));

    // inner core: flows inward while processing
    const coreGeo = new THREE.BufferGeometry();
    coreGeo.setAttribute("position", new THREE.BufferAttribute(fibonacciSphere(240, 0.5, 0.6, 3), 3));
    coreGeo.setAttribute("size", new THREE.BufferAttribute(new Float32Array(240).fill(0.8), 1));
    const coreMat = nodeMat.clone();
    coreMat.uniforms = uniforms;
    const core = new THREE.Points(coreGeo, coreMat);
    group.add(core);

    // holographic rings
    const rings: THREE.Line[] = [];
    const ringMat = new THREE.LineBasicMaterial({ color: new THREE.Color(...CYAN), transparent: true, opacity: 0.3, blending: THREE.AdditiveBlending, depthWrite: false });
    [[1.32, 1.15, 0.2], [1.5, 0.35, -0.5], [1.22, -0.6, 0.9]].forEach(([r, tx, tz], i) => {
      const pts: THREE.Vector3[] = [];
      for (let a = 0; a <= 256; a++) {
        const t = (a / 256) * Math.PI * 2;
        if (i === 1 && (a % 64) > 50) { pts.push(new THREE.Vector3(Math.cos(t) * r, 0, Math.sin(t) * r)); continue; }
        pts.push(new THREE.Vector3(Math.cos(t) * r, 0, Math.sin(t) * r));
      }
      const line = new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts), ringMat.clone());
      line.rotation.set(tx, 0, tz);
      rings.push(line);
      scene.add(line);
    });

    // glow
    const glow = new THREE.Sprite(new THREE.SpriteMaterial({ map: glowTexture(), color: new THREE.Color(...CYAN), transparent: true, opacity: 0.5, blending: THREE.AdditiveBlending, depthWrite: false }));
    glow.scale.setScalar(4.4);
    scene.add(glow);

    const resize = () => {
      const w = el.clientWidth, h = el.clientHeight;
      renderer.setSize(w, h, false);
      camera.aspect = w / Math.max(1, h);
      camera.updateProjectionMatrix();
    };
    const ro = new ResizeObserver(resize);
    ro.observe(el);
    resize();

    // smoothed parameters
    const cur = { ...LOOKS.OFFLINE, color: [...LOOKS.OFFLINE.color] as [number, number, number] };
    let mic = 0, out = 0, last = performance.now(), raf = 0, t = 0, rot = 0, slow = 0;
    const motion = reduced ? 0.3 : 1;

    const frame = (now: number) => {
      raf = requestAnimationFrame(frame);
      const dt = Math.min(0.05, (now - last) / 1000);
      if (dt < 1 / 62) return;                       // 60 fps cap
      last = now;
      if (dt > 0.03) { if (++slow > 40 && dpr > 1) { dpr = Math.max(1, dpr - 0.25); renderer.setPixelRatio(dpr); uniforms.uPixel.value = dpr; resize(); slow = 0; } } else slow = Math.max(0, slow - 1);
      const look = LOOKS[stateRef.current];
      const k = 1 - Math.exp(-dt * 4);
      (["glow", "spin", "amp", "inward", "ring", "bright"] as const).forEach((key) => (cur[key] += (look[key] - cur[key]) * k));
      for (let i = 0; i < 3; i++) cur.color[i] += (look.color[i] - cur.color[i]) * k;
      // real audio levels (RMS -> perceptual 0..1)
      const st = stateRef.current;
      const rawMic = st === "LISTENING" || st === "PROCESSING" ? Math.min(1, Math.sqrt(levels.current.mic()) * 2.6) : 0;
      const rawOut = Math.min(1, Math.sqrt(levels.current.out()) * 2.2);
      mic += (rawMic - mic) * (1 - Math.exp(-dt * (rawMic > mic ? 22 : 7)));
      out += (rawOut - out) * (1 - Math.exp(-dt * (rawOut > out ? 26 : 8)));
      t += dt * motion;
      rot += dt * cur.spin * motion;
      uniforms.uTime.value = t;
      uniforms.uAmp.value = cur.amp * motion;
      uniforms.uMic.value = mic * motion;
      uniforms.uOut.value = out * motion;
      uniforms.uInward.value = cur.inward * motion;
      uniforms.uBright.value = cur.bright;
      uniforms.uColor.value.setRGB(cur.color[0], cur.color[1], cur.color[2]);
      group.rotation.y = rot;
      group.rotation.x = Math.sin(t * 0.13) * 0.18;
      group.position.y = Math.sin(t * 0.6) * 0.03 * (st === "OFFLINE" ? 0 : 1);
      core.rotation.y = -rot * 2.2;
      core.rotation.z = rot * 0.7;
      rings.forEach((r, i) => {
        r.rotation.y += dt * motion * (0.05 + cur.spin * (i + 1) * 0.35) * (i % 2 ? -1 : 1);
        (r.material as THREE.LineBasicMaterial).opacity = cur.ring * (0.22 - i * 0.05) * (1 + out * 0.8);
        (r.material as THREE.LineBasicMaterial).color.setRGB(cur.color[0], cur.color[1], cur.color[2]);
        r.scale.setScalar(1 + out * 0.04 + mic * 0.03);
      });
      glow.material.opacity = cur.glow * (0.65 + out * 0.6 + mic * 0.4);
      glow.material.color.setRGB(cur.color[0], cur.color[1], cur.color[2]);
      renderer.render(scene, camera);
    };
    raf = requestAnimationFrame(frame);
    const vis = () => {
      cancelAnimationFrame(raf);
      if (!document.hidden) { last = performance.now(); raf = requestAnimationFrame(frame); }
    };
    document.addEventListener("visibilitychange", vis);

    return () => {
      cancelAnimationFrame(raf);
      document.removeEventListener("visibilitychange", vis);
      ro.disconnect();
      scene.traverse((o) => {
        const m = o as THREE.Mesh;
        m.geometry?.dispose();
        const mat = m.material as THREE.Material | THREE.Material[] | undefined;
        (Array.isArray(mat) ? mat : mat ? [mat] : []).forEach((x) => x.dispose());
      });
      renderer.dispose();
      el.removeChild(renderer.domElement);
    };
  }, [levels]);

  return <div ref={host} className="absolute inset-0" aria-hidden="true" />;
}
