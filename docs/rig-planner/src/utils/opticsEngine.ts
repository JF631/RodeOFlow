
export interface CameraSpec {
  id: string;
  name: string;
  interface: 'USB3' | 'GigE';
  sensorWidthMm: number;
  sensorHeightMm: number;
  resX: number;
  resY: number;
  pixelPitchUm: number;
  maxFps: number;
  bodyLengthMm: number;
  nirEnhanced: boolean;
  mount: 'C' | 'CS';
  references?: { authors: string; year: number; doi: string; use: string }[]; // papers naming this exact model
}

export interface LensSpec {
  id: string;
  name: string;
  focalLengthMm: number;
  minFNumber: number;
  lengthMm: number;
  filterThread: string;
  sm1Adapter: string;
  recommendedView: 'face' | 'body';
  minObjectDistanceMm: number; // closest focus without extension tubes
  imageCircleMm: number; // largest sensor diagonal the lens covers
}

export interface ViewConfig {
  camera: CameraSpec;
  lens: LensSpec;
  solveMode: 'fov' | 'wd'; // 'fov' = design from target FOV, 'wd' = measure existing rig
  targetFovMm: number;
  manualClearanceMm: number;
  fNumber: number;
  elevationDeg: number;
  azimuthDeg: number;
  facingDirection: 'left' | 'right';
  fps: number;
  maxExposureUs: number;
  roiScale: number; // 0.4 to 1.0 of full sensor
}

export interface RigState {
  rigName: string;
  modality: 'two_photon' | 'widefield' | 'ephys' | 'behavior_only';
  masterDaq: string;
  showScreens: boolean;
  screenDistanceMm: number;
  face: ViewConfig;
  body: ViewConfig;
}

export interface ViewMetrics {
  workingDistanceMm: number;
  estimatedFrontClearanceMm: number;
  effectiveFovMm: number;
  magnification: number;
  pxPerMm: number;
  motionBlurPx: number;
  depthOfFieldMm: number;
  electronsPerPx: number;
  snr: number;
  roiW: number;
  roiH: number;
  bandwidthMBs: number;
  foreshortening: number;
  warnings: string[];
  mountAdapterMm: number;
  totalDepthMm: number; // subject to rear of camera, without cables
}

// Conservative margin for internal principal plane + SM1/filter stack
const frontMargin = (modality: RigState['modality']) => (modality === 'two_photon' ? 30 : 20);

// All catalog lenses are C-mount; CS-mount cameras need a 5 mm spacer
export const mountAdapterMm = (camera: CameraSpec) => (camera.mount === 'CS' ? 5 : 0);

// Smallest target FOV at which the subject is still within the lens focus range
export function minFocusableFovMm(view: ViewConfig, modality: RigState['modality']): number {
  const { camera, lens, roiScale } = view;
  const wd = lens.minObjectDistanceMm + frontMargin(modality);
  return Math.ceil((camera.sensorWidthMm * roiScale * (wd - lens.focalLengthMm)) / lens.focalLengthMm);
}

export function clampToLens(view: ViewConfig, modality: RigState['modality']): ViewConfig {
  return {
    ...view,
    targetFovMm: Math.max(view.targetFovMm, minFocusableFovMm(view, modality)),
    manualClearanceMm: Math.max(view.manualClearanceMm, view.lens.minObjectDistanceMm),
  };
}

export function computeViewMetrics(
  view: ViewConfig,
  modality: RigState['modality'],
  isFace: boolean
): ViewMetrics {
  const { camera, lens, elevationDeg, fps, maxExposureUs, roiScale } = view;
  const fNumber = Math.max(lens.minFNumber, view.fNumber);
  const warnings: string[] = [];

  const effSensorW = camera.sensorWidthMm * roiScale;
  const roiW = Math.round(camera.resX * roiScale);
  const roiH = Math.round(camera.resY * roiScale);

  const frontMarginMm = frontMargin(modality);

  let workingDistanceMm: number;
  let estimatedFrontClearanceMm: number;
  let effectiveFovMm: number;
  let magnification: number;

  if (view.solveMode === 'wd') {
    // Existing-rig mode: user measures front-of-lens clearance with a ruler
    estimatedFrontClearanceMm = Math.max(0, view.manualClearanceMm);
    workingDistanceMm = Math.max(lens.focalLengthMm + 1, estimatedFrontClearanceMm + frontMarginMm);
    magnification = lens.focalLengthMm / (workingDistanceMm - lens.focalLengthMm);
    effectiveFovMm = effSensorW / magnification;
  } else {
    // Design mode: user picks desired FOV, solver computes distance
    effectiveFovMm = view.targetFovMm;
    magnification = effSensorW / effectiveFovMm;
    workingDistanceMm = lens.focalLengthMm * (1 / magnification + 1);
    estimatedFrontClearanceMm = Math.max(0, workingDistanceMm - frontMarginMm);
  }

  // Spatial scale at the focal plane
  const pxPerMm = roiW / effectiveFovMm;

  // Peak mystacial pad tissue translation (~60 mm/s during fast 14-24 Hz bouts;
  // distal whisker tips exceed 200-400 mm/s and require much shorter exposures.)
  const peakVelocityMmS = isFace ? 60 : 100;
  const exposureSec = maxExposureUs / 1e6;
  const motionBlurPx = peakVelocityMmS * exposureSec * pxPerMm;

  // Depth of Field (DoF) assuming circle of confusion c = 2 * pixel pitch
  const cocMm = 2 * (camera.pixelPitchUm / 1000);
  const depthOfFieldMm = (2 * fNumber * cocMm * (1 + magnification)) / (magnification * magnification);

  // 1st-order radiometric brightness estimate (constant-current 850 nm LED)
  const ledPowerW = 0.5;          // 500 mW radiant flux
  const beamRadiusM = 0.05;       // 50 mm spot radius on the mouse
  const albedo = 0.3;             // dark C57BL/6 fur at 850 nm (~0.2-0.4)
  const filterTrans = modality === 'two_photon' ? 0.75 : 0.90;
  const qe850 = camera.nirEnhanced ? 0.30 : 0.08;
  const pixelPitchM = camera.pixelPitchUm * 1e-6;
  const photonEnergyJ = 2.34e-19; // h*c / 850 nm

  const irradianceWm2 = ledPowerW / (Math.PI * beamRadiusM * beamRadiusM);
  const powerPerPxW =
    (irradianceWm2 * albedo * filterTrans * pixelPitchM * pixelPitchM) /
    (4 * fNumber * fNumber * Math.pow(1 + magnification, 2));

  const electronsPerPx = (powerPerPxW * exposureSec * qe850) / photonEnergyJ;
  const readNoiseE = 6;
  const snr = electronsPerPx / Math.sqrt(electronsPerPx + readNoiseE * readNoiseE);

  // USB3 / GigE sustained payload estimate (Mono8 + 15% overhead)
  const bandwidthMBs = (roiW * roiH * 1 * fps * 1.15) / 1e6;

  // Perspective foreshortening from elevation angle
  const foreshortening = Math.cos((elevationDeg * Math.PI) / 180);

  if (fps > camera.maxFps) {
    warnings.push(`Target ${fps} fps exceeds camera max (${camera.maxFps} fps).`);
  }
  if (maxExposureUs > 1e6 / fps) {
    warnings.push(`Exposure (${maxExposureUs} µs) exceeds frame interval (${Math.round(1e6 / fps)} µs at ${fps} fps).`);
  }
  if (isFace && pxPerMm < 15) {
    warnings.push(`Low face resolution (${pxPerMm.toFixed(1)} px/mm < 15 px/mm target).`);
  }
  if (motionBlurPx > 2.0) {
    warnings.push(`High motion blur (${motionBlurPx.toFixed(2)} px). Lower max exposure time.`);
  }
  if (electronsPerPx < 500) {
    warnings.push(
      `The final image might be too dark (estimated SNR ${snr.toFixed(0)}). You might need to open aperture (lower f/#), add IR LED power in your final setup, or increase exposure time.`
    );
  }
  if (isFace && depthOfFieldMm < 5) {
    warnings.push(`Shallow Depth of Field (${depthOfFieldMm.toFixed(1)} mm) at f/${fNumber.toFixed(1)} — eye / nose / whiskerpad may drift out of focus.`);
  }
  if (elevationDeg > 25) {
    warnings.push(`Steep elevation (${elevationDeg}°): foreshortening ${(foreshortening * 100).toFixed(0)}%.`);
  }
  if (modality === 'two_photon' && !camera.nirEnhanced) {
    warnings.push('2P modality recommends an NIR-enhanced CMOS sensor for 850 nm light.');
  }

  if (estimatedFrontClearanceMm < lens.minObjectDistanceMm - 0.5) {
    warnings.push(
      `Lens cannot focus at ${estimatedFrontClearanceMm.toFixed(0)} mm (minimum ${lens.minObjectDistanceMm} mm). Increase the distance or add an extension tube.`
    );
  }
  const diagonalMm = Math.hypot(camera.sensorWidthMm, camera.sensorHeightMm);
  // 0.3 mm tolerance for nominal format sizes
  if (diagonalMm > lens.imageCircleMm + 0.3) {
    const roiAffected = diagonalMm * roiScale > lens.imageCircleMm + 0.3;
    warnings.push(
      `Lens does not cover the full sensor (${diagonalMm.toFixed(1)} mm diagonal vs ${lens.imageCircleMm} mm image circle). ` +
        (roiAffected ? 'Expect dark corners at the current ROI.' : 'The current ROI crop stays inside the covered area though.')
    );
  }

  const adapterMm = mountAdapterMm(camera);

  return {
    mountAdapterMm: adapterMm,
    totalDepthMm: estimatedFrontClearanceMm + lens.lengthMm + adapterMm + camera.bodyLengthMm,
    workingDistanceMm,
    estimatedFrontClearanceMm,
    effectiveFovMm,
    magnification,
    pxPerMm,
    motionBlurPx,
    depthOfFieldMm,
    electronsPerPx,
    snr,
    roiW,
    roiH,
    bandwidthMBs,
    foreshortening,
    warnings,
  };
}

export function generateRigYaml(state: RigState, faceM: ViewMetrics, bodyM: ViewMetrics): string {
  return `rodeoflow_rig_version: "1.0"
rig_name: "${state.rigName}"
modality: "${state.modality}"

acquisition:
  master_daq: "${state.masterDaq}"
  trigger_source: "Line1"
  exposure_line_out: "Line3"

cameras:
  face:
    model: "${state.face.camera.name}"
    lens: "${state.face.lens.name}"
    serial_number: ""
    facing_direction: "${state.face.facingDirection}"
    solve_mode: "${state.face.solveMode}"
    fps: ${state.face.fps}
    focal_length_mm: ${state.face.lens.focalLengthMm}
    f_number: ${state.face.fNumber.toFixed(1)}
    depth_of_field_mm: ${faceM.depthOfFieldMm.toFixed(1)}
    est_electrons_per_px: ${Math.round(faceM.electronsPerPx)}
    est_snr: ${faceM.snr.toFixed(1)}
    working_distance_mm: ${faceM.workingDistanceMm.toFixed(1)}
    estimated_front_clearance_mm: ${faceM.estimatedFrontClearanceMm.toFixed(1)}
    effective_fov_mm: ${faceM.effectiveFovMm.toFixed(1)}
    px_per_mm: ${faceM.pxPerMm.toFixed(2)}
    elevation_deg: ${state.face.elevationDeg}
    azimuth_deg: ${state.face.azimuthDeg}
    camera_mount: "${state.face.camera.mount}"
    mount_adapter_mm: ${faceM.mountAdapterMm}
    lens_min_object_distance_mm: ${state.face.lens.minObjectDistanceMm}
    total_depth_mm: ${faceM.totalDepthMm.toFixed(0)}
    roi: [${faceM.roiW}, ${faceM.roiH}]
    max_exposure_us: ${state.face.maxExposureUs}
  body:
    model: "${state.body.camera.name}"
    lens: "${state.body.lens.name}"
    serial_number: ""
    facing_direction: "${state.body.facingDirection}"
    solve_mode: "${state.body.solveMode}"
    fps: ${state.body.fps}
    focal_length_mm: ${state.body.lens.focalLengthMm}
    f_number: ${state.body.fNumber.toFixed(1)}
    depth_of_field_mm: ${bodyM.depthOfFieldMm.toFixed(1)}
    est_electrons_per_px: ${Math.round(bodyM.electronsPerPx)}
    est_snr: ${bodyM.snr.toFixed(1)}
    working_distance_mm: ${bodyM.workingDistanceMm.toFixed(1)}
    estimated_front_clearance_mm: ${bodyM.estimatedFrontClearanceMm.toFixed(1)}
    effective_fov_mm: ${bodyM.effectiveFovMm.toFixed(1)}
    px_per_mm: ${bodyM.pxPerMm.toFixed(2)}
    elevation_deg: ${state.body.elevationDeg}
    azimuth_deg: ${state.body.azimuthDeg}
    camera_mount: "${state.body.camera.mount}"
    mount_adapter_mm: ${bodyM.mountAdapterMm}
    lens_min_object_distance_mm: ${state.body.lens.minObjectDistanceMm}
    total_depth_mm: ${bodyM.totalDepthMm.toFixed(0)}
    roi: [${bodyM.roiW}, ${bodyM.roiH}]
    max_exposure_us: ${state.body.maxExposureUs}
`;
}

export function generateBomCsv(state: RigState, totalBandwidthMBs: number): string {
  const rows: string[][] = [
    ['Category', 'Component', 'Notes'],
    ['Face Camera', state.face.camera.name, `${state.face.camera.interface}, ${state.face.camera.resX}x${state.face.camera.resY}, ${state.face.fps} fps`],
    ['Face Lens', state.face.lens.name, `f/${state.face.fNumber.toFixed(1)}, Filter thread: ${state.face.lens.filterThread}`],
    ['Body Camera', state.body.camera.name, `${state.body.camera.interface}, ${state.body.camera.resX}x${state.body.camera.resY}, ${state.body.fps} fps`],
    ['Body Lens', state.body.lens.name, `f/${state.body.fNumber.toFixed(1)}, Filter thread: ${state.body.lens.filterThread}`],
  ];

  const cameras = [state.face.camera, state.body.camera];
  if (cameras.some((c) => c.interface === 'USB3')) {
    rows.push([
      'USB3 Interface Card',
      totalBandwidthMBs > 380 ? 'Basler 4HC-5G-4Port (4x dedicated controllers)' : 'Basler 1HC-10G-2Port',
      `Estimated load: ${totalBandwidthMBs.toFixed(1)} MB/s`,
    ]);
  }
  const gigE = cameras.filter((c) => c.interface === 'GigE').length;
  if (gigE > 0) {
    rows.push(['GigE network card', `Gigabit Ethernet, ${gigE} port(s), PoE`, 'One port per GigE camera (or supply separate camera power)']);
  }

  if (state.modality === 'two_photon' || state.modality === 'widefield') {
    const filterNote =
      state.modality === 'two_photon'
        ? '850/40 nm hard-coated bandpass (Ø25 mm) to block 920-1040 nm 2P laser & screen light'
        : '850/40 nm bandpass (or ≥800 nm longpass) to block visible LEDs and screen light';

    rows.push(['IR filter (x2)', 'Thorlabs FBH850-40', filterNote]);
    rows.push(['Body filter adapter', `Thorlabs ${state.body.lens.sm1Adapter}`, `Adapts ${state.body.lens.filterThread} to SM1`]);
    rows.push(['Face filter adapter', `Thorlabs ${state.face.lens.sm1Adapter}`, `Adapts ${state.face.lens.filterThread} to SM1`]);
  }

  // Behaviour cameras need IR light in every modality
  rows.push(['IR illumination (x2)', 'Thorlabs LIU850A', 'Constant-current 850 nm LED (avoid PWM flicker)']);

  for (const [label, view] of [['Face', state.face], ['Body', state.body]] as const) {
    if (view.camera.mount === 'CS') {
      rows.push([`${label} mount adapter`, 'C-to-CS adapter ring (5 mm)', 'Required for a C-mount lens on a CS-mount camera (check whether it ships with the camera)']);
    }
  }

  rows.push([
    'Note: Cables (optional)',
    'Right-angle USB3 & GPIO connectors',
    'Recommended if rear clearance near VR screens/enclosures is tight (~20 mm vs. ~65 mm for straight connectors). Check vendor compatibility.',
  ]);
  rows.push([
    'DISCLAIMER',
    'Verify before ordering',
    'Estimates only (FOV, WD, DoF, SNR, adapters, bandwidth). Not guaranteed to work with your specific rig—always confirm mechanical fit, thread specs, and lighting against manufacturer datasheets before purchasing.',
  ]);

  return rows.map((r) => r.map((cell) => `"${cell.replace(/"/g, '""')}"`).join(',')).join('\n');
}

export function downloadTextFile(filename: string, content: string, mime = 'text/plain') {
  const blob = new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  a.click();
  URL.revokeObjectURL(url);
}