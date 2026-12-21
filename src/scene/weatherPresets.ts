export type WeatherPresetId =
  | 'morning_dew'
  | 'sunny'
  | 'rainy_wet'
  | 'dusk'
  | 'evening_lamp';

export interface WeatherPreset {
  readonly id: WeatherPresetId;
  readonly label: string;
  readonly shortLabel: string;
  readonly bgUrl: string;
  readonly dirLightColor: number;
  readonly dirLightIntensity: number;
  readonly dirLightPos: readonly [number, number, number];
  readonly hemiSkyColor: number;
  readonly hemiGroundColor: number;
  readonly hemiIntensity: number;
  readonly fogColor: number;
  readonly fogDensity: number;
  readonly lampColor: number;
  readonly lampIntensity: number;
  readonly lampPos: readonly [number, number, number];
  readonly bgTint: number;
  readonly exposure: number;
  readonly rainOpacity: number;
  readonly lampEmissive: number;
}

export const WEATHER_PRESETS: ReadonlyArray<WeatherPreset> = [
  {
    id: 'morning_dew',
    label: '晨露微光',
    shortLabel: '晨露',
    bgUrl: '/art/bg_morning_dew.webp',
    dirLightColor: 0xffe0b5,
    dirLightIntensity: 3.1,
    dirLightPos: [-10.5, 7.5, -3.5],
    hemiSkyColor: 0xc2d4e6,
    hemiGroundColor: 0x4b4034,
    hemiIntensity: 0.68,
    fogColor: 0x9aaab5,
    fogDensity: 0.008,
    lampColor: 0xffd2a0,
    lampIntensity: 0.0,
    lampPos: [-5.6, 2.2, -4.6],
    bgTint: 0xdde7ef,
    exposure: 1.02,
    rainOpacity: 0.0,
    lampEmissive: 0.0
  },
  {
    id: 'sunny',
    label: '晴朗树影',
    shortLabel: '晴天',
    bgUrl: '/art/bg_sunny.webp',
    dirLightColor: 0xfff2d8,
    dirLightIntensity: 3.6,
    dirLightPos: [9.5, 11.0, 5.0],
    hemiSkyColor: 0xd4e8ff,
    hemiGroundColor: 0x5c4c3a,
    hemiIntensity: 0.72,
    fogColor: 0xbacbd6,
    fogDensity: 0.004,
    lampColor: 0xffe0b0,
    lampIntensity: 0.0,
    lampPos: [-5.6, 2.2, -4.6],
    bgTint: 0xffffff,
    exposure: 1.0,
    rainOpacity: 0.0,
    lampEmissive: 0.0
  },
  {
    id: 'rainy_wet',
    label: '雨天积水',
    shortLabel: '雨天',
    bgUrl: '/art/bg_rainy_wet.webp',
    dirLightColor: 0xbfd0e0,
    dirLightIntensity: 2.1,
    dirLightPos: [-6.5, 10.5, 4.5],
    hemiSkyColor: 0x8ea1b2,
    hemiGroundColor: 0x3b4044,
    hemiIntensity: 0.85,
    fogColor: 0x6f7e8a,
    fogDensity: 0.011,
    lampColor: 0xffdca8,
    lampIntensity: 0.0,
    lampPos: [-5.6, 2.2, -4.6],
    bgTint: 0xc2d0dc,
    exposure: 0.98,
    rainOpacity: 0.58,
    lampEmissive: 0.0
  },
  {
    id: 'dusk',
    label: '黄昏暮色',
    shortLabel: '黄昏',
    bgUrl: '/art/bg_dusk.webp',
    dirLightColor: 0xff9d52,
    dirLightIntensity: 3.4,
    dirLightPos: [-12.0, 4.8, -2.5],
    hemiSkyColor: 0x8a7494,
    hemiGroundColor: 0x432f22,
    hemiIntensity: 0.6,
    fogColor: 0x7c5947,
    fogDensity: 0.008,
    lampColor: 0xffaa5a,
    lampIntensity: 3.5,
    lampPos: [-5.6, 2.2, -4.6],
    bgTint: 0xf2d5be,
    exposure: 1.0,
    rainOpacity: 0.0,
    lampEmissive: 0.6
  },
  {
    id: 'evening_lamp',
    label: '傍晚煤油灯',
    shortLabel: '煤油灯',
    bgUrl: '/art/bg_evening_lamp.webp',
    dirLightColor: 0x5c7aa8,
    dirLightIntensity: 0.55,
    dirLightPos: [7.0, 9.0, -7.0],
    hemiSkyColor: 0x304260,
    hemiGroundColor: 0x261a12,
    hemiIntensity: 0.42,
    fogColor: 0x18202c,
    fogDensity: 0.01,
    lampColor: 0xffae52,
    lampIntensity: 48.0,
    lampPos: [-5.6, 2.8, -3.6],
    bgTint: 0x8d9cb8,
    exposure: 1.08,
    rainOpacity: 0.0,
    lampEmissive: 2.8
  }
];

export function getWeatherPreset(id: WeatherPresetId): WeatherPreset {
  return WEATHER_PRESETS.find((p) => p.id === id) ?? WEATHER_PRESETS[1];
}

/**
 * Selects courtyard lighting & backdrop automatically based on real local wall-clock time:
 * - 05:00 - 08:59: Morning dew (晨露微光)
 * - 09:00 - 16:59: Daytime — realistic 75% sunny (晴朗树影) / 25% rainy (雨天积水)
 * - 17:00 - 18:59: Dusk (黄昏暮色)
 * - 19:00 - 04:59: Night (傍晚煤油灯)
 */
export function resolveAutoWeatherPreset(daytimeChoice?: 'sunny' | 'rainy_wet', date = new Date()): WeatherPresetId {
  const hour = date.getHours();
  if (hour >= 5 && hour < 9) return 'morning_dew';
  if (hour >= 9 && hour < 17) {
    if (daytimeChoice) return daytimeChoice;
    return Math.random() < 0.75 ? 'sunny' : 'rainy_wet';
  }
  if (hour >= 17 && hour < 19) return 'dusk';
  return 'evening_lamp';
}
