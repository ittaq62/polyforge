// Three.js viewer: PBR / clay / wireframe / base colour / normals, framing, grid, animations.
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { DRACOLoader } from "three/addons/loaders/DRACOLoader.js";
import { RoomEnvironment } from "three/addons/environments/RoomEnvironment.js";
import { MeshoptDecoder } from "three/addons/libs/meshopt_decoder.module.js";

export class Viewer {
  constructor(canvas) {
    this.canvas = canvas;
    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true, preserveDrawingBuffer: true });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.toneMapping = THREE.AgXToneMapping ?? THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.0;
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFShadowMap;

    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(35, 1, 0.01, 1000);
    this.camera.position.set(2, 1.4, 2.6);
    this.controls = new OrbitControls(this.camera, canvas);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.08;

    const pmrem = new THREE.PMREMGenerator(this.renderer);
    this.envStudio = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
    this.scene.environment = this.envStudio;
    this.lightPresets = ["studio", "soleil", "neutre"];
    this.lightIndex = 0;

    this.key = new THREE.DirectionalLight(0xffffff, 1.6);
    this.key.position.set(3, 5, 4);
    this.key.castShadow = true;
    this.key.shadow.mapSize.set(2048, 2048);
    this.key.shadow.bias = -0.0005;
    this.scene.add(this.key);
    this.hemi = new THREE.HemisphereLight(0xffffff, 0x444455, 0.25);
    this.scene.add(this.hemi);

    this.ground = new THREE.Mesh(new THREE.PlaneGeometry(1, 1), new THREE.ShadowMaterial({ opacity: 0.28 }));
    this.ground.rotation.x = -Math.PI / 2;
    this.ground.receiveShadow = true;
    this.scene.add(this.ground);
    this.grid = new THREE.GridHelper(1, 20, 0x555a6a, 0x30333f);
    this.grid.material.transparent = true;
    this.grid.material.opacity = 0.55;
    this.scene.add(this.grid);

    this.backgrounds = [null, new THREE.Color(0x2a2d36), new THREE.Color(0xe9eaee)];
    this.bgIndex = 0;

    this.loader = new GLTFLoader();
    const draco = new DRACOLoader();
    draco.setDecoderPath("/static/vendor/three/examples/jsm/libs/draco/gltf/");
    this.loader.setDRACOLoader(draco);
    this.loader.setMeshoptDecoder(MeshoptDecoder);

    this.root = null;
    this.mode = "pbr";
    this.mixer = null;
    this.actions = [];
    this.clock = new THREE.Timer();
    this.clock.connect(document);
    this.onStats = () => {};
    this.onAnimations = () => {};

    new ResizeObserver(() => this.resize()).observe(canvas.parentElement);
    this.resize();
    this.renderer.setAnimationLoop(() => this.tick());
  }

  resize() {
    const el = this.canvas.parentElement;
    const w = el.clientWidth, h = el.clientHeight;
    if (!w || !h) return;
    this.renderer.setSize(w, h, false);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
  }

  tick() {
    this.clock.update();
    const dt = Math.min(this.clock.getDelta(), 0.1);
    if (this.mixer) this.mixer.update(dt);
    this.controls.update();
    this.renderer.render(this.scene, this.camera);
  }

  clear() {
    if (this.root) {
      this.scene.remove(this.root);
      this.root.traverse((o) => {
        if (o.isMesh) {
          o.geometry?.dispose();
          for (const m of [].concat(o.userData.origMaterial || o.material)) {
            for (const k in m) if (m[k] && m[k].isTexture) m[k].dispose();
            m.dispose?.();
          }
        }
      });
    }
    if (this.skeleton) { this.scene.remove(this.skeleton); this.skeleton.dispose?.(); }
    this.skeleton = null;
    this.root = null;
    this.mixer = null;
    this.actions = [];
    this.onStats("");
    this.onAnimations([], 0);
  }

  async load(url) {
    const gltf = await this.loader.loadAsync(url);
    this.clear();
    const root = gltf.scene;
    let tris = 0, verts = 0;
    // sharp textures at grazing angles (the default filtering blurs them along the view direction)
    const aniso = this.renderer.capabilities.getMaxAnisotropy();
    root.traverse((o) => {
      if (o.isMesh) {
        o.castShadow = true;
        o.receiveShadow = true;
        o.userData.origMaterial = o.material;
        for (const m of [].concat(o.material)) {
          for (const k of ["map", "normalMap", "roughnessMap", "metalnessMap", "emissiveMap", "aoMap"]) {
            if (m[k] && m[k].isTexture) { m[k].anisotropy = aniso; m[k].needsUpdate = true; }
          }
        }
        const g = o.geometry;
        verts += g.attributes.position.count;
        tris += g.index ? g.index.count / 3 : g.attributes.position.count / 3;
      }
    });
    this.root = root;
    this.scene.add(root);
    const box = new THREE.Box3().setFromObject(root);
    const size = box.getSize(new THREE.Vector3());
    const center = box.getCenter(new THREE.Vector3());
    this.frame(box);
    const fmt = (v) => (v >= 1 ? v.toFixed(2) + " m" : (v * 100).toFixed(1) + " cm");
    this.onStats(`${Math.round(tris).toLocaleString("fr-FR")} triangles · ${verts.toLocaleString("fr-FR")} sommets · ` +
      `${fmt(size.x)} × ${fmt(size.y)} × ${fmt(size.z)}`);
    let skinned = false;
    root.traverse((o) => { if (o.isSkinnedMesh) skinned = true; });
    if (skinned) {
      this.skeleton = new THREE.SkeletonHelper(root);
      this.skeleton.visible = !!this.showSkeleton;
      this.scene.add(this.skeleton);
    }
    if (gltf.animations && gltf.animations.length) {
      this.mixer = new THREE.AnimationMixer(root);
      this.actions = gltf.animations.map((clip) => ({ name: clip.name, action: this.mixer.clipAction(clip) }));
      let first = this.actions.findIndex((a) => /^idle/i.test(a.name));
      if (first < 0) first = 0;
      this.onAnimations(this.actions.map((a) => a.name), first);
      this.playAnimation(first);
    } else if (skinned) {
      this.onAnimations([], 0, true);
    }
    this.setMode(this.mode);
    void center;
    return { tris, verts, size };
  }

  frame(box) {
    const size = box.getSize(new THREE.Vector3());
    const center = box.getCenter(new THREE.Vector3());
    const radius = Math.max(size.length() / 2, 1e-3);
    const dist = radius / Math.sin(THREE.MathUtils.degToRad(this.camera.fov / 2)) * 1.08;
    const dir = new THREE.Vector3(0.55, 0.38, 1).normalize();
    this.camera.position.copy(center).addScaledVector(dir, dist);
    this.camera.near = dist / 100;
    this.camera.far = dist * 100;
    this.camera.updateProjectionMatrix();
    this.controls.target.copy(center);
    this.controls.minDistance = radius * 0.2;
    this.controls.maxDistance = dist * 6;
    this.controls.update();
    const groundSize = Math.max(size.x, size.z, size.y) * 4;
    this.ground.scale.set(groundSize, groundSize, 1);
    this.ground.position.y = box.min.y;
    this.grid.scale.set(groundSize, 1, groundSize);
    this.grid.position.y = box.min.y + 1e-4;
    const s = this.key.shadow.camera;
    const r = radius * 2;
    s.left = -r; s.right = r; s.top = r; s.bottom = -r; s.near = 0.01; s.far = dist * 6;
    // offset along the normal of about one shadow-map texel, whatever the size of the object: no self-shadow acne
    this.key.shadow.normalBias = (2 * r / this.key.shadow.mapSize.x) * 1.5;
    this.key.position.copy(center).add(new THREE.Vector3(radius * 2, radius * 4, radius * 3));
    this.key.target.position.copy(center);
    this.key.target.updateMatrixWorld();
    s.updateProjectionMatrix();
  }

  setMode(mode) {
    this.mode = mode;
    if (!this.root) return;
    this.root.traverse((o) => {
      if (!o.isMesh) return;
      const orig = o.userData.origMaterial;
      const first = Array.isArray(orig) ? orig[0] : orig;
      let mat;
      switch (mode) {
        case "clay":
          mat = new THREE.MeshStandardMaterial({ color: 0xbdbdc4, roughness: 0.75, metalness: 0 });
          break;
        case "wire":
          mat = new THREE.MeshBasicMaterial({ color: 0x9d8bff, wireframe: true });
          break;
        case "albedo":
          mat = new THREE.MeshBasicMaterial({ map: first?.map || null, color: first?.map ? 0xffffff : (first?.color || 0xcccccc) });
          break;
        case "normal":
          mat = new THREE.MeshNormalMaterial();
          break;
        default:
          mat = orig;
      }
      if (o.material !== orig && o.material !== mat) o.material.dispose?.();
      o.material = mat;
    });
  }

  playAnimation(i) {
    if (!this.mixer) return;
    this.actions.forEach((a, k) => {
      if (k === i) a.action.reset().fadeIn(0.2).play();
      else a.action.fadeOut(0.2);
    });
    this.paused = false;
  }

  toggleSkeleton() {
    this.showSkeleton = !this.showSkeleton;
    if (this.skeleton) this.skeleton.visible = this.showSkeleton;
    return this.showSkeleton;
  }

  togglePause() {
    if (!this.mixer) return false;
    this.paused = !this.paused;
    this.mixer.timeScale = this.paused ? 0 : 1;
    return this.paused;
  }

  toggleRotate() {
    this.controls.autoRotate = !this.controls.autoRotate;
    this.controls.autoRotateSpeed = 1.6;
    return this.controls.autoRotate;
  }

  toggleGrid() {
    const v = !this.grid.visible;
    this.grid.visible = v;
    this.ground.visible = v;
    return v;
  }

  cycleLight() {
    this.lightIndex = (this.lightIndex + 1) % this.lightPresets.length;
    const p = this.lightPresets[this.lightIndex];
    if (p === "studio") { this.scene.environment = this.envStudio; this.scene.environmentIntensity = 1; this.key.intensity = 1.6; this.key.color.set(0xffffff); this.hemi.intensity = 0.25; }
    if (p === "soleil") { this.scene.environment = this.envStudio; this.scene.environmentIntensity = 0.55; this.key.intensity = 3.2; this.key.color.set(0xfff0dc); this.hemi.intensity = 0.5; }
    if (p === "neutre") { this.scene.environment = this.envStudio; this.scene.environmentIntensity = 1.4; this.key.intensity = 0.2; this.hemi.intensity = 0.1; }
    return p;
  }

  cycleBackground() {
    this.bgIndex = (this.bgIndex + 1) % this.backgrounds.length;
    this.scene.background = this.backgrounds[this.bgIndex];
  }

  screenshot(name = "capture") {
    this.renderer.render(this.scene, this.camera);
    const a = document.createElement("a");
    a.href = this.canvas.toDataURL("image/png");
    a.download = `${name}.png`;
    a.click();
  }
}
