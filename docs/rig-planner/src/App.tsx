
import React, { useMemo, useState } from 'react';
import * as THREE from 'three';
import { Canvas, useFrame, useThree } from '@react-three/fiber';
import { OrbitControls, Grid, Html } from '@react-three/drei';
import { Download, AlertTriangle, CheckCircle2, Camera, Sliders } from 'lucide-react';
import catalog from './data/hardwareCatalog.json';
import {
  type CameraSpec,
  type LensSpec,
  type RigState,
  type ViewMetrics,
  computeViewMetrics,
  clampToLens,
  minFocusableFovMm,
  generateRigYaml,
  generateBomCsv,
  downloadTextFile,
} from './utils/opticsEngine';

const CATALOG_CAMERAS = catalog.cameras as CameraSpec[];
const LENSES = catalog.lenses as LensSpec[];

const CUSTOM_CAMERA_TEMPLATE: CameraSpec = {
  id: 'custom',
  name: 'Custom Camera',
  interface: 'USB3',
  sensorWidthMm: 7.07,
  sensorHeightMm: 5.3,
  resX: 1440,
  resY: 1080,
  pixelPitchUm: 4.91,
  maxFps: 120,
  bodyLengthMm: 42,
  nirEnhanced: true,
  mount: 'C',
};

const CUSTOM_LENS_TEMPLATE: LensSpec = {
  id: 'custom',
  name: 'Custom Lens',
  focalLengthMm: 25,
  minFNumber: 1.8,
  lengthMm: 35,
  minObjectDistanceMm: 150,
  imageCircleMm: 11,
  filterThread: 'Check lens datasheet',
  sm1Adapter: 'Verify thread adapter',
  recommendedView: 'face',
};

const INLAY_W = 220;
const INLAY_H = 124;
const INLAY_PAD = 14;
const INLAY_GAP = 10;

// Largest rectangle with the camera's aspect ratio, centred in the inlay box
function fitInlay(x: number, y: number, aspect: number): [number, number, number, number] {
  const w = Math.min(INLAY_W, INLAY_H * aspect);
  const h = w / aspect;
  return [x + (INLAY_W - w) / 2, y + (INLAY_H - h) / 2, w, h];
}

function mmToScene(mm: number) {
  return mm / 100; // 1 scene unit = 100 mm
}

function computeCameraTransform(
  clearanceMm: number,
  target: [number, number, number],
  elevationDeg: number,
  azimuthDeg: number
) {
  const clearance = Math.max(0.05, mmToScene(clearanceMm));
  const el = (elevationDeg * Math.PI) / 180;
  const az = (azimuthDeg * Math.PI) / 180;
  const targetVec = new THREE.Vector3(target[0], target[1], target[2]);
  const offset = new THREE.Vector3(
    clearance * Math.cos(el) * Math.sin(az),
    clearance * Math.sin(el),
    clearance * Math.cos(el) * Math.cos(az)
  );
  const camPos = targetVec.clone().add(offset);
  return { camPos, targetVec, clearance };
}

function verticalFovDeg(fovMm: number, clearanceMm: number, aspect: number) {
  const horizHalfRad = Math.atan(fovMm / 2 / Math.max(1, clearanceMm));
  const vertHalfRad = Math.atan(Math.tan(horizHalfRad) / Math.max(0.1, aspect));
  return THREE.MathUtils.radToDeg(2 * vertHalfRad);
}

// Whisker pad centre and radius, in head coordinates
// thickness: lower = flatter pad. tilt: follows the taper of the snout.
const PAD = { x: 0.12, y: -0.027, z: 0.03, r: 0.026, thickness: 0.2, tilt: 0.38 };
const WHISKER_ROWS = [-1, 0, 1];
const WHISKER_COLS = [0, 2]; // 0 = rear, 3 = front

// Rows x columns per side; rear whiskers are longer and swept further back
const WHISKERS = [-1, 1].flatMap((side) =>
  WHISKER_ROWS.flatMap((row) =>
    WHISKER_COLS.map((col) => {
      const dx = -0.018 + col * 0.012;
      const dy = row * 0.01;
      // point on the outer surface of the flattened pad
      const inside = 1 - (dx / (PAD.r * 1.2)) ** 2 - (dy / (PAD.r * 0.85)) ** 2;
      const dz = PAD.r * PAD.thickness * Math.sqrt(Math.max(0, inside));
      const base = new THREE.Vector3(dx, dy, side * dz)
        .applyAxisAngle(new THREE.Vector3(0, 1, 0), side * PAD.tilt)
        .add(new THREE.Vector3(PAD.x, PAD.y, side * PAD.z));
      const dir = new THREE.Vector3(-0.75 + col * 0.35, row * 0.28 - 0.12, side).normalize();
      const length = 0.13 - col * 0.022;
      return {
        length,
        position: base.addScaledVector(dir, length / 2),
        quaternion: new THREE.Quaternion().setFromUnitVectors(new THREE.Vector3(0, 1, 0), dir),
      };
    })
  )
);

function ProceduralMouse() {
  const furColor = '#4b5563'; // C57BL/6 dark charcoal fur (use '#cbd5e1' for albino/white)
  const skinColor = '#d69e9e';
  const eyeColor = '#09090b';

  // Smooth tail curving backward from the rump along the midline (z = 0),
  // resting on top of the treadmill belt once shifted up by +0.19
  const tailGeo = useMemo(() => {
    const curve = new THREE.CatmullRomCurve3([
      new THREE.Vector3(-0.29, -0.09, 0),
      new THREE.Vector3(-0.42, -0.11, 0),
      new THREE.Vector3(-0.56, -0.155, 0),
      new THREE.Vector3(-0.69, -0.178, 0),
    ]);
    return new THREE.TubeGeometry(curve, 20, 0.011, 10, false);
  }, []);

  return (
    <group position={[0, 0, 0]}>
      {/* Linear treadmill belt (top surface exactly at y = 0) */}
      <mesh position={[-0.12, -0.02, 0]}>
        <boxGeometry args={[1.6, 0.04, 0.55]} />
        <meshStandardMaterial color="#1e293b" roughness={0.9} />
      </mesh>

      {/* Front & rear rollers */}
      {[-0.92, 0.68].map((x, i) => (
        <mesh key={`roller-${i}`} position={[x, -0.02, 0]} rotation={[Math.PI / 2, 0, 0]}>
          <cylinderGeometry args={[0.02, 0.02, 0.56, 16]} />
          <meshStandardMaterial color="#475569" metalness={0.5} roughness={0.4} />
        </mesh>
      ))}

      {/* (~81 mm nose-rump) and paws seated on y = 0 */}
      <group position={[0, 0.285, 0]} scale={[1.5, 1.5, 1.35]}>
        {/* Compact torso (~54 mm nose-to-rump in scene scale: 1 unit = 100 mm) */}
        <mesh position={[-0.13, -0.055, 0]} rotation={[0, 0, Math.PI / 2 + 0.08]} scale={[0.96, 1.0, 0.92]}>
          <capsuleGeometry args={[0.102, 0.14, 12, 24]} />
          <meshStandardMaterial color={furColor} roughness={0.92} />
        </mesh>

        {/* Slimmer haunches tucked closely into the rear torso */}
        {[-0.052, 0.052].map((z, i) => (
          <mesh key={`hind-${i}`} position={[-0.21, -0.105, z]} scale={[0.9, 0.85, 0.55]}>
            <sphereGeometry args={[0.068, 16, 16]} />
            <meshStandardMaterial color={furColor} roughness={0.92} />
          </mesh>
        ))}

        {/* Front & hind paws seated under chest and haunches */}
        {[-0.055, 0.055].map((z, i) => (
          <React.Fragment key={`paws-${i}`}>
            {/* Front paw */}
            <mesh position={[-0.04, -0.172, z * 0.88]} scale={[1.25, 0.45, 0.65]}>
              <sphereGeometry args={[0.03, 12, 12]} />
              <meshStandardMaterial color={skinColor} roughness={0.7} />
            </mesh>
            {/* Hind paw */}
            <mesh position={[-0.22, -0.178, z * 0.98]} scale={[1.5, 0.38, 0.65]}>
              <sphereGeometry args={[0.033, 12, 12]} />
              <meshStandardMaterial color={skinColor} roughness={0.7} />
            </mesh>
          </React.Fragment>
        ))}

        {/* Head */}
        <group position={[0.06, 0.025, 0]}>
          <mesh scale={[1.22, 0.95, 1.0]}>
            <sphereGeometry args={[0.092, 24, 24]} />
            <meshStandardMaterial color={furColor} roughness={0.9} />
          </mesh>

          {/* Short tapered snout */}
          <mesh position={[0.112, -0.016, 0]} rotation={[0, 0, -Math.PI / 2 - 0.08]}>
            <cylinderGeometry args={[0.022, 0.056, 0.084, 24]} />
            <meshStandardMaterial color={furColor} roughness={0.9} />
          </mesh>
          {/* Rounded muzzle end */}
          <mesh position={[0.153, -0.02, 0]}>
            <sphereGeometry args={[0.022, 16, 16]} />
            <meshStandardMaterial color={furColor} roughness={0.9} />
          </mesh>

          {/* Small pink nose tip with nostrils */}
          <mesh position={[0.171, -0.018, 0]} scale={[0.8, 0.85, 1.1]}>
            <sphereGeometry args={[0.011, 16, 16]} />
            <meshStandardMaterial color={skinColor} roughness={0.4} />
          </mesh>
          {[-0.006, 0.006].map((z, i) => (
            <mesh key={`nostril-${i}`} position={[0.179, -0.016, z]}>
              <sphereGeometry args={[0.0028, 8, 8]} />
              <meshStandardMaterial color={eyeColor} />
            </mesh>
          ))}

          {/* Whisker pads */}
          {[-1, 1].map((side) => (
            <mesh
              key={`pad-${side}`}
              position={[PAD.x, PAD.y, side * PAD.z]}
              rotation={[0, side * PAD.tilt, 0]}
              scale={[1.2, 0.85, PAD.thickness]}
            >
              <sphereGeometry args={[PAD.r, 20, 20]} />
              <meshStandardMaterial color={furColor} roughness={0.95} />
            </mesh>
          ))}

          {/* Whiskers rooted on the pads */}
          {WHISKERS.map((w, i) => (
            <mesh key={`whisker-${i}`} position={w.position} quaternion={w.quaternion}>
              <cylinderGeometry args={[0.0003, 0.0012, w.length, 5]} />
              <meshBasicMaterial color="#cbd5e1" transparent opacity={0.8} />
            </mesh>
          ))}

          {/* Rounded ears */}
          {[-0.068, 0.068].map((z, i) => (
            <group
              key={`ear-${i}`}
              position={[-0.04, 0.075, z]}
              rotation={[z > 0 ? -0.35 : 0.35, z > 0 ? -0.25 : 0.25, 0.25]}
            >
              <mesh scale={[0.4, 1.05, 0.9]}>
                <sphereGeometry args={[0.048, 16, 16]} />
                <meshStandardMaterial color={furColor} roughness={0.9} />
              </mesh>
              <mesh position={[0.012, 0, 0]} scale={[0.25, 0.8, 0.7]}>
                <sphereGeometry args={[0.042, 16, 16]} />
                <meshStandardMaterial color={skinColor} roughness={0.75} />
              </mesh>
            </group>
          ))}

          {/* Glossy dark eyes */}
          {[-0.066, 0.066].map((z, i) => (
            <mesh key={`eye-${i}`} position={[0.05, 0.02, z]}>
              <sphereGeometry args={[0.019, 16, 16]} />
              <meshStandardMaterial color={eyeColor} roughness={0.1} metalness={0.2} />
            </mesh>
          ))}
        </group>

        {/* Smoothly attached tail */}
        <mesh geometry={tailGeo}>
          <meshStandardMaterial color={skinColor} roughness={0.65} />
        </mesh>
      </group>
    </group>
  );
}

function CameraRig3D({
  label,
  color,
  metrics,
  fps,
  target,
  elevationDeg,
  azimuthDeg,
  fovMm,
  adapterMm,
}: {
  label: string;
  color: string;
  metrics: ViewMetrics;
  fps: number;
  target: [number, number, number];
  elevationDeg: number;
  azimuthDeg: number;
  fovMm: number;
  adapterMm: number;
}) {
  const adapter = mmToScene(adapterMm);
  const lensLength = 0.36;
  const lensCenterZ = lensLength / 2; // front glass sits exactly at local z = 0

  const { position, quaternion, clearance } = useMemo(() => {
    const { camPos, targetVec, clearance } = computeCameraTransform(
      metrics.estimatedFrontClearanceMm,
      target,
      elevationDeg,
      azimuthDeg
    );
    const rotMat = new THREE.Matrix4().lookAt(camPos, targetVec, new THREE.Vector3(0, 1, 0));
    const quat = new THREE.Quaternion().setFromRotationMatrix(rotMat);
    return { position: camPos, quaternion: quat, clearance };
  }, [metrics.estimatedFrontClearanceMm, elevationDeg, azimuthDeg, target]);

  const fovHalf = mmToScene(fovMm / 2);
  const heightAboveBeltMm = position.y * 100;

  return (
    <group position={position} quaternion={quaternion}>
      {/* Lens barrel: front face is at local z = 0 */}
      <mesh position={[0, 0, lensCenterZ]} rotation={[Math.PI / 2, 0, 0]}>
        <cylinderGeometry args={[0.13, 0.14, lensLength, 24]} />
        <meshStandardMaterial color={color} metalness={0.3} roughness={0.5} />
      </mesh>

      {/* Camera body behind the lens */}
      {adapter > 0 && (
        <mesh position={[0, 0, lensLength + adapter / 2]} rotation={[Math.PI / 2, 0, 0]}>
          <cylinderGeometry args={[0.11, 0.11, adapter, 24]} />
          <meshStandardMaterial color="#cbd5e1" metalness={0.6} roughness={0.3} />
        </mesh>
      )}
      <mesh position={[0, 0, lensLength + adapter + 0.215]}>
        <boxGeometry args={[0.29, 0.29, 0.43]} />
        <meshStandardMaterial color="#1f2937" metalness={0.5} roughness={0.4} />
      </mesh>

      {/* Translucent FOV cone: tip at lens front (z = 0), base at target plane (z = -clearance) */}
      <mesh position={[0, 0, -clearance / 2]} rotation={[Math.PI / 2, Math.PI / 4, 0]}>
        <coneGeometry args={[fovHalf, clearance, 4, 1, true]} />
        <meshBasicMaterial color={color} transparent opacity={0.18} side={THREE.DoubleSide} />
      </mesh>

      <Html position={[0, 0.35, lensLength + 0.2]} center distanceFactor={6}>
        <div
          className="desktop-only"
          style={{
            background: 'rgba(15, 23, 42, 0.85)',
            color: '#f8fafc',
            border: `1px solid ${color}`,
            borderRadius: 6,
            padding: '2px 8px',
            fontSize: 11,
            whiteSpace: 'nowrap',
            fontFamily: 'system-ui, sans-serif',
          }}
        >
          {label} ({fps} fps · {metrics.estimatedFrontClearanceMm.toFixed(0)} mm WD · {heightAboveBeltMm.toFixed(0)} mm elevated)
        </div>
      </Html>
    </group>
  );
}

function CameraInlays({
  state,
  faceM,
  bodyM,
}: {
  state: RigState;
  faceM: ViewMetrics;
  bodyM: ViewMetrics;
}) {
  const { gl, scene, camera, size } = useThree();
  const faceCam = useMemo(() => new THREE.PerspectiveCamera(35, INLAY_W / INLAY_H, 0.05, 30), []);
  const bodyCam = useMemo(() => new THREE.PerspectiveCamera(35, INLAY_W / INLAY_H, 0.05, 30), []);
  const raycaster = useMemo(() => new THREE.Raycaster(), []);
  const rayDir = useMemo(() => new THREE.Vector3(), []);

  const isBlocked = (camPos: THREE.Vector3, targetVec: THREE.Vector3, screens?: THREE.Object3D) => {
    if (!screens) return false;
    rayDir.subVectors(targetVec, camPos);
    const dist = rayDir.length();
    if (dist <= 0) return false;
    raycaster.set(camPos, rayDir.normalize());
    raycaster.near = 0.01;
    raycaster.far = dist;
    return raycaster.intersectObject(screens, true).length > 0;
  };

  useFrame(() => {
    const faceAspect = faceM.roiW / Math.max(1, faceM.roiH);
    const bodyAspect = bodyM.roiW / Math.max(1, bodyM.roiH);
    const screens = scene.getObjectByName('stim-screens');

    // 1. Main viewport
    gl.setScissorTest(false);
    gl.setViewport(0, 0, size.width, size.height);
    gl.clear();
    gl.render(scene, camera);

    if (size.width < 520 || size.height < INLAY_H * 2 + 40) return;

    gl.setScissorTest(true);
    const x = size.width - INLAY_W - INLAY_PAD;

    // 2. Face Cam inlay (top-right)
    const faceY = size.height - INLAY_PAD - INLAY_H;
    const faceT = computeCameraTransform(
      faceM.estimatedFrontClearanceMm,
      [0.18, 0.31, 0],
      state.face.elevationDeg,
      state.face.azimuthDeg
    );
    if (!isBlocked(faceT.camPos, faceT.targetVec, screens)) {
      faceCam.aspect = faceAspect;
      faceCam.fov = verticalFovDeg(faceM.effectiveFovMm, faceM.estimatedFrontClearanceMm, faceAspect);
      faceCam.position.copy(faceT.camPos);
      faceCam.lookAt(faceT.targetVec);
      faceCam.updateProjectionMatrix();

      gl.setViewport(...fitInlay(x, faceY, faceAspect));
      gl.setScissor(x, faceY, INLAY_W, INLAY_H);
      gl.clear();
      gl.render(scene, faceCam);
    }

    // 3. Body Cam inlay (stacked below Face Cam)
    const bodyY = faceY - INLAY_GAP - INLAY_H;
    const bodyT = computeCameraTransform(
      bodyM.estimatedFrontClearanceMm,
      [-0.20, 0.20, 0],
      state.body.elevationDeg,
      state.body.azimuthDeg
    );
    if (!isBlocked(bodyT.camPos, bodyT.targetVec, screens)) {
      bodyCam.aspect = bodyAspect;
      bodyCam.fov = verticalFovDeg(bodyM.effectiveFovMm, bodyM.estimatedFrontClearanceMm, bodyAspect);
      bodyCam.position.copy(bodyT.camPos);
      bodyCam.lookAt(bodyT.targetVec);
      bodyCam.updateProjectionMatrix();

      gl.setViewport(...fitInlay(x, bodyY, bodyAspect));
      gl.setScissor(x, bodyY, INLAY_W, INLAY_H);
      gl.clear();
      gl.render(scene, bodyCam);
    }

    gl.setScissorTest(false);
  }, 1);

  return null;
}

function RigScene({
  state,
  faceM,
  bodyM,
}: {
  state: RigState;
  faceM: ViewMetrics;
  bodyM: ViewMetrics;
}) {
  const screenDist = mmToScene(state.screenDistanceMm);

  return (
    <>
      <ambientLight intensity={0.65} />
      <directionalLight position={[4, 6, 4]} intensity={1.1} />
      <Grid infiniteGrid fadeDistance={8} cellColor="#334155" sectionColor="#475569" position={[0, -0.04, 0]} />

      <ProceduralMouse />

      {/* 2P Objective Cone */}
      {state.modality === 'two_photon' && (
        <group position={[0.09, 0.58, 0]}>
          <mesh>
            <cylinderGeometry args={[0.07, 0.03, 0.26, 24]} />
            <meshStandardMaterial color="#0ea5e9" transparent opacity={0.45} metalness={0.4} />
          </mesh>
          <Html position={[0, 0.22, 0]} center distanceFactor={6}>
            <div style={{ color: '#38bdf8', fontSize: 10, fontWeight: 600, fontFamily: 'system-ui', whiteSpace: 'nowrap' }}>
              2P Objective (920 nm)
            </div>
          </Html>
        </group>
      )}

      {/* Dual Visual Stimulus Screens */}
      {state.showScreens && (
        <group name="stim-screens">
          <mesh position={[screenDist * 0.7, 0.1, -screenDist * 0.7]} rotation={[0, -Math.PI / 4, 0]}>
            <boxGeometry args={[1.4, 0.9, 0.05]} />
            <meshStandardMaterial
              color="#64748b"
              emissive="#38bdf8"
              emissiveIntensity={0.35}
              transparent
              opacity={0.75}
            />
          </mesh>
          <mesh position={[screenDist * 0.7, 0.1, screenDist * 0.7]} rotation={[0, Math.PI / 4, 0]}>
            <boxGeometry args={[1.4, 0.9, 0.05]} />
            <meshStandardMaterial
              color="#64748b"
              emissive="#38bdf8"
              emissiveIntensity={0.35}
              transparent
              opacity={0.75}
            />
          </mesh>
        </group>
      )}

      <CameraRig3D
        label="Face Cam"
        color="#22c55e"
        metrics={faceM}
        fps={state.face.fps}
        target={[0.18, 0.31, 0]}
        elevationDeg={state.face.elevationDeg}
        azimuthDeg={state.face.azimuthDeg}
        fovMm={faceM.effectiveFovMm}
        adapterMm={faceM.mountAdapterMm}
      />
      <CameraRig3D
        label="Body Cam"
        color="#a855f7"
        metrics={bodyM}
        fps={state.body.fps}
        target={[-0.20, 0.20, 0]}
        elevationDeg={state.body.elevationDeg}
        azimuthDeg={state.body.azimuthDeg}
        fovMm={bodyM.effectiveFovMm}
        adapterMm={bodyM.mountAdapterMm}
      />

      <OrbitControls makeDefault />
      <CameraInlays state={state} faceM={faceM} bodyM={bodyM} />
    </>
  );
}

const DEFAULT_FACE_LENS = LENSES.find((l) => l.recommendedView === 'face') ?? LENSES[0];
const DEFAULT_BODY_LENS = LENSES.find((l) => l.recommendedView === 'body') ?? LENSES[1] ?? LENSES[0];

const initialState: RigState = {
  rigName: '2P_Treadmill_Rig_A',
  modality: 'two_photon',
  masterDaq: 'NI USB-6212 (BNC)',
  showScreens: true,
  screenDistanceMm: 140,
  face: {
    camera: CATALOG_CAMERAS[0],
    lens: DEFAULT_FACE_LENS,
    solveMode: 'fov',
    targetFovMm: 28,
    manualClearanceMm: 180,
    fNumber: DEFAULT_FACE_LENS.minFNumber,
    elevationDeg: 10,
    azimuthDeg: 25,
    facingDirection: 'right',
    fps: 100,
    maxExposureUs: 500,
    roiScale: 0.65,
  },
  body: {
    camera: CATALOG_CAMERAS[0],
    lens: DEFAULT_BODY_LENS,
    solveMode: 'fov',
    targetFovMm: 120,
    manualClearanceMm: 220,
    fNumber: Math.max(DEFAULT_BODY_LENS.minFNumber, 2.8),
    elevationDeg: 18,
    azimuthDeg: 0, // same +Z side as Face Cam (25°); 0° is pure side profile
    facingDirection: 'right',
    fps: 50, // clean 2:1 divisor of 100 fps
    maxExposureUs: 1000,
    roiScale: 0.8,
  },
};

const clampState = (s: RigState): RigState => ({
  ...s,
  face: clampToLens(s.face, s.modality),
  body: clampToLens(s.body, s.modality),
});

export default function App() {
  const [state, setState] = useState<RigState>(() => clampState(initialState));
  const [activeTab, setActiveTab] = useState<'face' | 'body'>('face');
  const [showDisclaimer, setShowDisclaimer] = useState(true);

  const faceM = useMemo(
    () => computeViewMetrics(state.face, state.modality, true),
    [state.face, state.modality]
  );
  const bodyM = useMemo(
    () => computeViewMetrics(state.body, state.modality, false),
    [state.body, state.modality]
  );

  // const totalBandwidthMBs = faceM.bandwidthMBs + bodyM.bandwidthMBs;
  const usbLoadMBs =
    (state.face.camera.interface === 'USB3' ? faceM.bandwidthMBs : 0) +
    (state.body.camera.interface === 'USB3' ? bodyM.bandwidthMBs : 0);
  const hiFps = Math.max(state.face.fps, state.body.fps);
  const loFps = Math.min(state.face.fps, state.body.fps);
  const nonIntegerRatio = loFps > 0 && hiFps % loFps !== 0;

  // Raw pixel throughput (for Mono8, 1 MB/s === 1 MPix/s)
  const totalRawMBs = (faceM.bandwidthMBs + bodyM.bandwidthMBs) / 1.15;

  // Storage estimates
  const rawGBPerHour = totalRawMBs * 3.6;
  const estLosslessGBPerHour = rawGBPerHour / 2.5; // FFV1 on typical dark IR mouse video
  const estH264GBPerHour = rawGBPerHour / 20;      // Visually lossless H.264/H.265 (~15-30x typical)

  // Recommended real-time encoder tier
  let encoderRecommendation: string;
  if (totalRawMBs <= 100) {
    encoderRecommendation = 'CPU (x264, fast / veryfast preset)';
  } else if (totalRawMBs <= 350) {
    encoderRecommendation = 'CPU (x264, superfast preset) or NVENC (NVIDIA GPU required!)';
  } else if (totalRawMBs <= 800) {
    encoderRecommendation = 'NVENC recommended (high pixel rate - NVIDIA GPU required!)';
  } else {
    encoderRecommendation = 'Exceeds single NVENC processing capabilities — crop ROI or lower FPS';
  }

  const allWarnings = [
    ...faceM.warnings.map((w) => `Face: ${w}`),
    ...bodyM.warnings.map((w) => `Body: ${w}`),
    ...(nonIntegerRatio
      ? [`Frame rates (${state.face.fps} / ${state.body.fps} fps) are not an integer ratio — use a clean divisor (e.g., 100/50 or 120/60) for exact DAQ sync.`]
      : []),
    ...(usbLoadMBs > 380
      ? [`USB3 load ${usbLoadMBs.toFixed(0)} MB/s exceeds single 5 Gbps controller.`]
      : []),
    ...(totalRawMBs > 350
      ? [`Raw pixel rate ${totalRawMBs.toFixed(0)} MB/s (MPix/s): use GPU/NVENC for on-the-fly compression or crop ROI.`]
      : []),
  ];

  const activeView = state[activeTab];
  const activeMetrics = activeTab === 'face' ? faceM : bodyM;
  const updateView = (patch: Partial<typeof activeView>) => {
    setState((prev) => clampState({ ...prev, [activeTab]: { ...prev[activeTab], ...patch } }));
  };

  const minFov = minFocusableFovMm(activeView, state.modality);

  const updateCustomCamera = (patch: Partial<CameraSpec>) => {
    const nextCam: CameraSpec = { ...activeView.camera, ...patch, id: 'custom', references: undefined };
    nextCam.pixelPitchUm = Number(((nextCam.sensorWidthMm * 1000) / Math.max(1, nextCam.resX)).toFixed(2));
    updateView({ camera: nextCam });
  };

  const updateCustomLens = (patch: Partial<LensSpec>) => {
    const nextLens: LensSpec = { ...activeView.lens, ...patch, id: 'custom' };
    updateView({
      lens: nextLens,
      fNumber: Math.max(nextLens.minFNumber, activeView.fNumber),
    });
  };

  return (
    <div className="rig-app" style={styles.app}>
      {showDisclaimer && (
        <div
          style={{
            position: 'fixed',
            inset: 0,
            background: 'rgba(2, 6, 23, 0.78)',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'center',
            zIndex: 20000000,
            padding: 16,
          }}
        >
          <div
            style={{
              background: '#1e293b',
              border: '1.5px solid #ef4444',
              borderRadius: 10,
              maxWidth: 460,
              width: '100%',
              padding: 20,
              boxShadow: '0 20px 50px rgba(0,0,0,0.6)',
              display: 'flex',
              flexDirection: 'column',
              gap: 12,
            }}
          >
            <div style={{ display: 'flex', alignItems: 'center', gap: 8, color: '#f87171', fontWeight: 700, fontSize: 15 }}>
              <AlertTriangle size={18} />
              Disclaimer — Verify Before Ordering
            </div>
            <p style={{ margin: 0, fontSize: 13, lineHeight: 1.5, color: '#e2e8f0' }}>
              This planner provides <b>rough estimates only</b> (working distance, FOV, DoF, SNR, bandwidth) and is <b>not guaranteed to work</b> with every rig configuration.
              Always verify mechanical clearances, filter threads, and lighting against manufacturer datasheets before purchasing hardware.
            </p>
            <button
              onClick={() => setShowDisclaimer(false)}
              style={{
                background: '#dc2626',
                color: '#fff',
                border: 'none',
                borderRadius: 6,
                padding: '9px 14px',
                fontSize: 13,
                fontWeight: 600,
                cursor: 'pointer',
                alignSelf: 'flex-end',
              }}
            >
              I understand
            </button>
          </div>
        </div>
      )}
      {/* Left Sidebar */}
      <aside className="rig-sidebar" style={styles.sidebar}>
        <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginBottom: 14 }}>
          <img
            src="./RodeOFlow_black.png"
            alt="Logo"
            style={{ width: 22, height: 22, objectFit: 'contain' }}
          />
          <h1 style={{ fontSize: 16, fontWeight: 700, margin: 0 }}>RodeOFlow camera setup planner</h1>
        </div>

        <section style={styles.card}>
          <div style={styles.sectionTitle}>
            <Sliders size={14} /> Global Rig & Sync
          </div>
          <label style={styles.label}>
            Modality
            <select
              style={styles.input}
              value={state.modality}
              onChange={(e) => setState(clampState({ ...state, modality: e.target.value as RigState['modality'] }))}
            >
              <option value="two_photon">2-Photon (920–1040 nm)</option>
              <option value="widefield">Widefield</option>
              <option value="ephys">Neuropixels / Ephys</option>
              <option value="behavior_only">Behaviour only</option>
            </select>
          </label>
          <label style={styles.label}>
            Modality selection changes final materials.csv list only.
          </label>

          <div style={{ display: 'flex', gap: 12, marginTop: 4, fontSize: 12 }}>
            <div style={{ display: 'flex', gap: 12, marginTop: 4, fontSize: 12 }}>
            <label style={{ display: 'flex', alignItems: 'center', gap: 5 }}>
              <input
                type="checkbox"
                checked={state.showScreens}
                onChange={(e) => setState({ ...state, showScreens: e.target.checked })}
              />
              (VR) screens
            </label>
          </div>
          </div>
        </section>

        {/* Camera Tabs */}
        <div style={{ display: 'flex', gap: 6, marginBottom: 2 }}>
          {(['face', 'body'] as const).map((tab) => (
            <button
              key={tab}
              onClick={() => setActiveTab(tab)}
              style={{
                ...styles.tab,
                borderColor: activeTab === tab ? (tab === 'face' ? '#22c55e' : '#a855f7') : '#334155',
                background: activeTab === tab ? '#1e293b' : 'transparent',
              }}
            >
              <Camera size={13} /> {tab === 'face' ? 'Face Cam' : 'Body Cam'}
            </button>
          ))}
        </div>

        <section style={styles.card}>
          {/* Camera Selector */}
          <label style={styles.label}>
            Camera
            <select
              style={styles.input}
              value={activeView.camera.id}
              onChange={(e) => {
                if (e.target.value === 'custom') {
                  updateView({
                    camera: {
                      ...CUSTOM_CAMERA_TEMPLATE,
                      resX: activeView.camera.resX,
                      resY: activeView.camera.resY,
                      sensorWidthMm: activeView.camera.sensorWidthMm,
                      sensorHeightMm: activeView.camera.sensorHeightMm,
                      maxFps: activeView.camera.maxFps,
                      pixelPitchUm: activeView.camera.pixelPitchUm,
                      mount: activeView.camera.mount,
                    },
                  });
                } else {
                  const cam = CATALOG_CAMERAS.find((c) => c.id === e.target.value);
                  if (cam) updateView({ camera: cam });
                }
              }}
            >
              {CATALOG_CAMERAS.map((c) => (
                <option key={c.id} value={c.id}>
                  {c.name} ({c.resX}×{c.resY})
                </option>
              ))}
              <option value="custom">Custom Camera…</option>
            </select>
          </label>

          {/* Published examples for the selected camera */}
          {activeView.camera.id !== 'custom' && (
            <details key={activeView.camera.id} style={{ fontSize: 11.5, color: '#94a3b8' }}>
              <summary style={{ cursor: 'pointer' }}>
                Published examples ({activeView.camera.references?.length ?? 0})
              </summary>
              {activeView.camera.references?.map((r) => (
                <div key={r.doi} style={{ marginTop: 6 }}>
                  <a href={`https://doi.org/${r.doi}`} target="_blank" rel="noreferrer" style={{ color: '#38bdf8' }}>
                    {r.authors} ({r.year})
                  </a>
                  <div>{r.use}</div>
                </div>
              )) ?? <div style={{ marginTop: 6 }}>None confirmed yet.</div>}
            </details>
          )}

          {/* Custom Camera Specs */}
          {activeView.camera.id === 'custom' && (
            <div style={styles.customBox}>
              <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 6 }}>
                <label style={styles.label}>
                  Res X (px)
                  <input
                    type="number"
                    min={100}
                    max={8000}
                    style={styles.input}
                    value={activeView.camera.resX}
                    onChange={(e) => updateCustomCamera({ resX: Math.max(100, Number(e.target.value) || 0) })}
                  />
                </label>
                <label style={styles.label}>
                  Res Y (px)
                  <input
                    type="number"
                    min={100}
                    max={8000}
                    style={styles.input}
                    value={activeView.camera.resY}
                    onChange={(e) => updateCustomCamera({ resY: Math.max(100, Number(e.target.value) || 0) })}
                  />
                </label>
                <label style={styles.label}>
                  Sensor W (mm)
                  <input
                    type="number"
                    step={0.1}
                    min={1}
                    max={50}
                    style={styles.input}
                    value={activeView.camera.sensorWidthMm}
                    onChange={(e) => updateCustomCamera({ sensorWidthMm: Math.max(1, Number(e.target.value) || 0) })}
                  />
                </label>
                <label style={styles.label}>
                  Sensor H (mm)
                  <input
                    type="number"
                    step={0.1}
                    min={1}
                    max={50}
                    style={styles.input}
                    value={activeView.camera.sensorHeightMm}
                    onChange={(e) => updateCustomCamera({ sensorHeightMm: Math.max(1, Number(e.target.value) || 0) })}
                  />
                </label>
              </div>
              <label style={styles.label}>
                Max FPS
                <input
                  type="number"
                  min={10}
                  max={1000}
                  style={styles.input}
                  value={activeView.camera.maxFps}
                  onChange={(e) => updateCustomCamera({ maxFps: Math.max(10, Number(e.target.value) || 0) })}
                />
              </label>
              <label style={styles.label}>
                Lens mount
                <select
                  style={styles.input}
                  value={activeView.camera.mount}
                  onChange={(e) => updateCustomCamera({ mount: e.target.value as CameraSpec['mount'] })}
                >
                  <option value="C">C-mount</option>
                  <option value="CS">CS-mount (adds 5 mm adapter)</option>
                </select>
              </label>
              <div style={{ fontSize: 10.5, color: '#94a3b8' }}>
                Computed pixel pitch: <b>{activeView.camera.pixelPitchUm.toFixed(2)} µm</b>
              </div>
            </div>
          )}

          {/* Lens Selector */}
          <label style={styles.label}>
            Lens
            <select
              style={styles.input}
              value={activeView.lens.id}
              onChange={(e) => {
                if (e.target.value === 'custom') {
                  updateView({
                    lens: {
                      ...CUSTOM_LENS_TEMPLATE,
                      focalLengthMm: activeView.lens.focalLengthMm,
                      minFNumber: activeView.lens.minFNumber,
                      lengthMm: activeView.lens.lengthMm,
                      minObjectDistanceMm: activeView.lens.minObjectDistanceMm,
                      imageCircleMm: activeView.lens.imageCircleMm,
                      recommendedView: activeTab,
                    },
                  });
                } else {
                  const lens = LENSES.find((l) => l.id === e.target.value);
                  if (lens) {
                    updateView({
                      lens,
                      fNumber: Math.max(lens.minFNumber, activeView.fNumber),
                    });
                  }
                }
              }}
            >
              {LENSES.map((l) => (
                <option key={l.id} value={l.id}>
                  {l.name}
                </option>
              ))}
              <option value="custom">Custom Lens…</option>
            </select>
          </label>

          {/* Custom Lens Specs */}
          {activeView.lens.id === 'custom' && (
            <div style={styles.customBox}>
              <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 6 }}>
                <label style={styles.label}>
                  Focal length (mm)
                  <input
                    type="number"
                    min={1}
                    max={200}
                    step={0.5}
                    style={styles.input}
                    value={activeView.lens.focalLengthMm}
                    onChange={(e) => updateCustomLens({ focalLengthMm: Math.max(1, Number(e.target.value) || 1) })}
                  />
                </label>
                <label style={styles.label}>
                  Min f/#
                  <input
                    type="number"
                    min={0.95}
                    max={16}
                    step={0.1}
                    style={styles.input}
                    value={activeView.lens.minFNumber}
                    onChange={(e) => updateCustomLens({ minFNumber: Math.max(0.95, Number(e.target.value) || 0.95) })}
                  />
                </label>
                <label style={styles.label}>
                  Min focus dist. (mm)
                  <input
                    type="number"
                    min={10}
                    max={2000}
                    step={5}
                    style={styles.input}
                    value={activeView.lens.minObjectDistanceMm}
                    onChange={(e) => updateCustomLens({ minObjectDistanceMm: Math.max(10, Number(e.target.value) || 10) })}
                  />
                </label>
                <label style={styles.label}>
                  Image circle (mm)
                  <input
                    type="number"
                    min={3}
                    max={45}
                    step={0.5}
                    style={styles.input}
                    value={activeView.lens.imageCircleMm}
                    onChange={(e) => updateCustomLens({ imageCircleMm: Math.max(3, Number(e.target.value) || 3) })}
                  />
                </label>
              </div>
              <label style={styles.label}>
                Lens length (mm)
                <input
                  type="number"
                  min={5}
                  max={200}
                  step={0.5}
                  style={styles.input}
                  value={activeView.lens.lengthMm}
                  onChange={(e) => updateCustomLens({ lengthMm: Math.max(5, Number(e.target.value) || 5) })}
                />
              </label>
            </div>
          )}

          {/* Aperture (f/#) Slider */}
          <label style={styles.label}>
            Aperture: <b>f/{activeView.fNumber.toFixed(1)}</b>{' '}
            <span style={{ color: '#94a3b8' }}>
              (DoF: {activeMetrics.depthOfFieldMm.toFixed(1)} mm · min f/{activeView.lens.minFNumber.toFixed(1)})
            </span>
            <input
              type="range"
              min={activeView.lens.minFNumber}
              max={16}
              step={0.1}
              value={activeView.fNumber}
              onChange={(e) => updateView({ fNumber: Number(e.target.value) })}
              style={{ width: '100%' }}
            />
          </label>

          {/* Solve Mode Toggle */}
          <div style={{ display: 'flex', gap: 6 }}>
            <button
              onClick={() => updateView({ solveMode: 'fov', targetFovMm: Math.round(activeMetrics.effectiveFovMm) })}
              style={{
                ...styles.tab,
                fontSize: 11,
                padding: '5px 8px',
                borderColor: activeView.solveMode === 'fov' ? '#38bdf8' : '#334155',
                background: activeView.solveMode === 'fov' ? '#0f172a' : 'transparent',
              }}
            >
              Solve WD (from FOV)
            </button>
            <button
              onClick={() => updateView({ solveMode: 'wd', manualClearanceMm: Math.round(activeMetrics.estimatedFrontClearanceMm) })}
              style={{
                ...styles.tab,
                fontSize: 11,
                padding: '5px 8px',
                borderColor: activeView.solveMode === 'wd' ? '#38bdf8' : '#334155',
                background: activeView.solveMode === 'wd' ? '#0f172a' : 'transparent',
              }}
            >
              Solve FOV (from WD)
            </button>
          </div>

          {activeView.solveMode === 'fov' ? (
            <label style={styles.label}>
              Target FOV: <b>{activeView.targetFovMm} mm</b>{' '}
              <span style={{ color: '#94a3b8' }}>
                (→ {activeMetrics.estimatedFrontClearanceMm.toFixed(0)} mm WD)
              </span>
              <input
                type="range"
                min={Math.max(15, minFov)}
                max={Math.max(180, minFov)}
                value={activeView.targetFovMm}
                onChange={(e) => updateView({ targetFovMm: Number(e.target.value) })}
                style={{ width: '100%' }}
              />
            </label>
          ) : (
            <label style={styles.label}>
              Front Clearance (WD): <b>{activeView.manualClearanceMm} mm</b>{' '}
              <span style={{ color: '#94a3b8' }}>
                (→ {activeMetrics.effectiveFovMm.toFixed(0)} mm FOV)
              </span>
              <input
                type="range"
                min={activeView.lens.minObjectDistanceMm}
                max={600}
                step={5}
                value={activeView.manualClearanceMm}
                onChange={(e) => updateView({ manualClearanceMm: Number(e.target.value) })}
                style={{ width: '100%' }}
              />
            </label>
          )}

          <div style={{ fontSize: 10.5, color: '#94a3b8' }}>
            This lens minimal focus distance is {activeView.lens.minObjectDistanceMm} mm, so the smallest FOV here is {minFov} mm.
          </div>

          <label style={styles.label}>
            Frame Rate: <b>{activeView.fps} fps</b> ({(1e6 / activeView.fps).toFixed(0)} µs/frame)
            <input
              type="range"
              min={30}
              max={120}
              value={activeView.fps}
              onChange={(e) => updateView({ fps: Number(e.target.value) })}
              style={{ width: '100%' }}
            />
          </label>

          <label style={styles.label}>
            Elevation Angle: <b>{activeView.elevationDeg}°</b>
            <input
              type="range"
              min={0}
              max={55}
              value={activeView.elevationDeg}
              onChange={(e) => updateView({ elevationDeg: Number(e.target.value) })}
              style={{ width: '100%' }}
            />
          </label>

          <label style={styles.label}>
            Azimuth Angle: <b>{activeView.azimuthDeg}°</b>
            <input
              type="range"
              min={-150}
              max={150}
              value={activeView.azimuthDeg}
              onChange={(e) => updateView({ azimuthDeg: Number(e.target.value) })}
              style={{ width: '100%' }}
            />
          </label>

          <label style={styles.label}>
            ROI Crop Scale: <b>{Math.round(activeView.roiScale * 100)}%</b>
            <input
              type="range"
              min={0.4}
              max={1.0}
              step={0.05}
              value={activeView.roiScale}
              onChange={(e) => updateView({ roiScale: Number(e.target.value) })}
              style={{ width: '100%' }}
            />
          </label>

          <label style={styles.label}>
            Max Exposure (shutter): <b>{activeView.maxExposureUs} µs</b>
            <input
              type="range"
              min={200}
              max={4000}
              step={50}
              value={activeView.maxExposureUs}
              onChange={(e) => updateView({ maxExposureUs: Number(e.target.value) })}
              style={{ width: '100%' }}
            />
          </label>
        </section>

        {/* Computed Camera Metrics */}
        <section style={styles.card}>
          <div style={styles.sectionTitle}>Computed Camera Metrics</div>
          <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 6, fontSize: 12 }}>
            <div>Dist. to face: <b>{faceM.estimatedFrontClearanceMm.toFixed(0)} mm</b></div>
            <div>Dist. to body: <b>{bodyM.estimatedFrontClearanceMm.toFixed(0)} mm</b></div>
            <div>Face FOV: <b>{faceM.effectiveFovMm.toFixed(0)} mm</b></div>
            <div>Body FOV: <b>{bodyM.effectiveFovMm.toFixed(0)} mm</b></div>
            <div>Face scale: <b>{faceM.pxPerMm.toFixed(1)} px/mm</b></div>
            <div>Body scale: <b>{bodyM.pxPerMm.toFixed(1)} px/mm</b></div>
            <div>Face DoF: <b>{faceM.depthOfFieldMm.toFixed(1)} mm</b></div>
            <div>Body DoF: <b>{bodyM.depthOfFieldMm.toFixed(1)} mm</b></div>
            <div>Face motion blur: <b>{faceM.motionBlurPx.toFixed(2)} px</b></div>
            <div>Body motion blur: <b>{bodyM.motionBlurPx.toFixed(2)} px</b></div>
            <div>Face depth: <b>{faceM.totalDepthMm.toFixed(0)} mm</b></div>
            <div>Body depth: <b>{bodyM.totalDepthMm.toFixed(0)} mm</b></div>
            <div style={{ gridColumn: '1 / -1', color: '#94a3b8', fontSize: 11 }}>
              Depth = subject to camera rear (distance, lens, CS adapter, body), without cables.
            </div>
            <div>Face / Body FPS: <b>{state.face.fps} / {state.body.fps} fps</b></div>
          </div>
        </section>

        {/* Throughput & Storage */}
        <section style={styles.card}>
          <div style={styles.sectionTitle}>Throughput & Storage</div>
          <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 6, fontSize: 12 }}>
            <div>USB3 Load: <b>{usbLoadMBs.toFixed(0)} MB/s</b></div>
            <div>Raw Rate: <b>{totalRawMBs.toFixed(0)} MB/s</b></div>
            <div>Est. Raw: <b>{rawGBPerHour.toFixed(0)} GB/h</b></div>
            <div>Est. Lossless: <b>{estLosslessGBPerHour.toFixed(0)} GB/h</b></div>
            <div style={{ gridColumn: '1 / -1' }}>
              Est. H.264 / H.265: <b>{estH264GBPerHour.toFixed(0)} GB/h</b>
            </div>
          </div>
          <div style={{ fontSize: 11.5, color: '#94a3b8', marginTop: 2 }}>
            Encoder: <b style={{ color: '#e2e8f0' }}>{encoderRecommendation}</b>
          </div>
        </section>

        {/* Warnings */}
        <section style={styles.card}>
          {allWarnings.length === 0 ? (
            <div style={{ display: 'flex', alignItems: 'center', gap: 6, color: '#4ade80', fontSize: 12 }}>
              <CheckCircle2 size={14} /> All optical, sync, exposure & bandwidth checks passed.
            </div>
          ) : (
            <div style={{ display: 'flex', flexDirection: 'column', gap: 4 }}>
              {allWarnings.map((w, i) => (
                <div key={i} style={{ display: 'flex', gap: 6, color: '#fbbf24', fontSize: 11.5 }}>
                  <AlertTriangle size={13} style={{ flexShrink: 0, marginTop: 2 }} />
                  <span>{w}</span>
                </div>
              ))}
            </div>
          )}
        </section>

        {/* Exports */}
        <div style={{ display: 'flex', gap: 8 }}>
          <button
            style={{ ...styles.exportBtn, background: '#0284c7' }}
            onClick={() => downloadTextFile('rig_config.yaml', generateRigYaml(state, faceM, bodyM), 'text/yaml')}
          >
            <Download size={14} /> YAML
          </button>
          <button
            style={{ ...styles.exportBtn, background: '#334155' }}
            onClick={() => downloadTextFile('materials.csv', generateBomCsv(state, usbLoadMBs), 'text/csv')}
          >
            <Download size={14} /> Materials CSV
          </button>
        </div>
      </aside>

      {/* 3D Viewport */}
      <main className="rig-viewport">
        <Canvas camera={{ position: [4.8, 3.0, 5.4], fov: 42 }}>
          <color attach="background" args={['#0b1120']} />
          <RigScene state={state} faceM={faceM} bodyM={bodyM} />
        </Canvas>

        {/* Face Cam Inlay Frame */}
        <div
          className="desktop-only"
          style={{
            position: 'absolute',
            top: INLAY_PAD,
            right: INLAY_PAD,
            width: INLAY_W,
            height: INLAY_H,
            border: '1.5px solid #22c55e',
            borderRadius: 6,
            pointerEvents: 'none',
            boxSizing: 'border-box',
          }}
        >
          <div style={styles.inlayLabel}>
            Face Live · {faceM.roiW}×{faceM.roiH} px
          </div>
        </div>

        {/* Body Cam Inlay Frame */}
        <div
          className="desktop-only"
          style={{
            position: 'absolute',
            top: INLAY_PAD + INLAY_H + INLAY_GAP,
            right: INLAY_PAD,
            width: INLAY_W,
            height: INLAY_H,
            border: '1.5px solid #a855f7',
            borderRadius: 6,
            pointerEvents: 'none',
            boxSizing: 'border-box',
          }}
        >
          <div style={styles.inlayLabel}>
            Body Live · {bodyM.roiW}×{bodyM.roiH} px
          </div>
        </div>

        <div className="desktop-only" style={styles.scaleBadge}>
          <b style={{ color: '#e2e8f0' }}>Mouse ref. scale:</b> ~81 mm nose–rump · ~26 mm width
        </div>
        {/* <div className="desktop-only" style={styles.hint}>
          Drag to orbit · Scroll to zoom · Right-drag to pan
        </div> */}
      </main>
    </div>
  );
}

const styles: Record<string, React.CSSProperties> = {
  app: {
    background: '#0b1120',
    color: '#e2e8f0',
    fontFamily: 'system-ui, -apple-system, sans-serif',
  },
  sidebar: {
    padding: 14,
    background: '#0f172a',
    borderRight: '1px solid #1e293b',
    display: 'flex',
    flexDirection: 'column',
    gap: 10,
  },
  card: {
    background: '#1e293b',
    border: '1px solid #334155',
    borderRadius: 8,
    padding: 10,
    display: 'flex',
    flexDirection: 'column',
    gap: 8,
  },
  customBox: {
    background: '#0f172a',
    border: '1px solid #334155',
    borderRadius: 6,
    padding: 8,
    display: 'flex',
    flexDirection: 'column',
    gap: 6,
  },
  sectionTitle: {
    fontSize: 11,
    fontWeight: 700,
    textTransform: 'uppercase',
    letterSpacing: '0.05em',
    color: '#94a3b8',
    display: 'flex',
    alignItems: 'center',
    gap: 6,
  },
  label: {
    display: 'flex',
    flexDirection: 'column',
    gap: 4,
    fontSize: 12,
    color: '#cbd5e1',
  },
  input: {
    background: '#0f172a',
    color: '#f8fafc',
    border: '1px solid #475569',
    borderRadius: 6,
    padding: '5px 8px',
    fontSize: 12,
  },
  tab: {
    flex: 1,
    display: 'flex',
    alignItems: 'center',
    justifyContent: 'center',
    gap: 6,
    padding: '7px 10px',
    borderRadius: 6,
    border: '1px solid #334155',
    color: '#f8fafc',
    fontSize: 12,
    fontWeight: 600,
    cursor: 'pointer',
  },
  exportBtn: {
    flex: 1,
    display: 'flex',
    alignItems: 'center',
    justifyContent: 'center',
    gap: 6,
    padding: '9px 12px',
    borderRadius: 6,
    border: 'none',
    color: '#fff',
    fontSize: 12,
    fontWeight: 600,
    cursor: 'pointer',
  },
  inlayLabel: {
    position: 'absolute',
    top: 4,
    left: 6,
    fontSize: 10,
    fontWeight: 600,
    color: '#f8fafc',
    background: 'rgba(15, 23, 42, 0.78)',
    padding: '1px 6px',
    borderRadius: 4,
  },
  scaleBadge: {
    position: 'absolute',
    bottom: 12,
    left: 14,
    fontSize: 11,
    color: '#94a3b8',
    background: 'rgba(15, 23, 42, 0.78)',
    border: '1px solid #334155',
    padding: '5px 10px',
    borderRadius: 6,
    pointerEvents: 'none',
    lineHeight: 1.4,
  },
  hint: {
    position: 'absolute',
    bottom: 12,
    right: 14,
    fontSize: 11,
    color: '#64748b',
    background: 'rgba(15, 23, 42, 0.7)',
    padding: '4px 10px',
    borderRadius: 6,
    pointerEvents: 'none',
  },
};