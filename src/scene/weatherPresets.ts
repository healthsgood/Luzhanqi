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
    dirLightColor: 0xfff0dc,
    dirLightIntensity: 3.45,
    dirLightPos: [-7.5, 10.5, 2.5],
    hemiSkyColor: 0xe6eff8,
    hemiGroundColor: 0x6f604e,
    hemiIntensity: 0.92,
    fogColor: 0xb6c4cf,
    fogDensity: 0.004,
    lampColor: 0xffe4bc,
    lampIntensity: 0.0,
    lampPos: [-5.6, 2.2, -4.6],
    bgTint: 0xebf2f7,
    exposure: 1.05,
    rainOpacity: 0.0,
    lampEmissive: 0.0
  },
  {
    id: 'sunny',
    label: '晴朗树影',
    shortLabel: '晴天',
    bgUrl: '/art/bg_sunny.webp',
    dirLightColor: 0xfff4df,
    dirLightIntensity: 3.65,
    dirLightPos: [9.5, 11.0, 5.0],
    hemiSkyColor: 0xdceeff,
    hemiGroundColor: 0x6e5d49,
    hemiIntensity: 0.92,
    fogColor: 0xc8d7e0,
    fogDensity: 0.003,
    lampColor: 0xffe4bc,
    lampIntensity: 0.0,
    lampPos: [-5.6, 2.2, -4.6],
    bgTint: 0xffffff,
    exposure: 1.04,
    rainOpacity: 0.0,
    lampEmissive: 0.0
  },
  {
    id: 'rainy_wet',
    label: '雨天积水',
    shortLabel: '雨天',
    bgUrl: '/art/bg_rainy_wet.webp',
    dirLightColor: 0xebf2f8,
    dirLightIntensity: 3.35,
    dirLightPos: [-6.0, 11.0, 4.0],
    hemiSkyColor: 0xd8e4ef,
    hemiGroundColor: 0x686c70,
    hemiIntensity: 0.98,
    fogColor: 0x9aaab7,
    fogDensity: 0.004,
    lampColor: 0xffe4bc,
    lampIntensity: 0.0,
    lampPos: [-5.6, 2.2, -4.6],
    bgTint: 0xdde6ee,
    exposure: 1.06,
    rainOpacity: 0.18,
    lampEmissive: 0.0
  },
  {
    id: 'dusk',
    label: '黄昏暮色',
    shortLabel: '黄昏',
    bgUrl: '/art/bg_dusk.webp',
    dirLightColor: 0xffe4c8,
    dirLightIntensity: 3.45,
    dirLightPos: [-8.0, 10.0, 2.0],
    hemiSkyColor: 0xdfd4e6,
    hemiGroundColor: 0x6b5646,
    hemiIntensity: 0.92,
    fogColor: 0x9c7b6a,
    fogDensity: 0.004,
    lampColor: 0xffd09a,
    lampIntensity: 4.0,
    lampPos: [-5.6, 2.2, -4.6],
    bgTint: 0xf0ddd0,
    exposure: 1.05,
    rainOpacity: 0.0,
    lampEmissive: 0.55
  },
  {
    id: 'evening_lamp',
    label: '傍晚煤油灯',
    shortLabel: '煤油灯',
    bgUrl: '/art/bg_evening_lamp.webp',
    dirLightColor: 0xfff1dc,
    dirLightIntensity: 3.25,
    dirLightPos: [4.5, 11.5, 4.0],
    hemiSkyColor: 0xdbe5f4,
    hemiGroundColor: 0x6b5a49,
    hemiIntensity: 0.96,
    fogColor: 0x263142,
    fogDensity: 0.004,
    lampColor: 0xffd194,
    lampIntensity: 18.0,
    lampPos: [0.2, 6.2, 0.8],
    bgTint: 0xaab7cc,
    exposure: 1.06,
    rainOpacity: 0.0,
    lampEmissive: 2.2
  }
];

export function getWeatherPreset(id: WeatherPresetId): WeatherPreset {
  return WEATHER_PRESETS.find((p) => p.id === id) ?? WEATHER_PRESETS[1];
}

const WEATHER_IDS: ReadonlySet<string> = new Set(WEATHER_PRESETS.map((p) => p.id));

/**
 * Selects courtyard lighting & backdrop automatically based on real local wall-clock time:
 * - 05:00 - 08:59: Morning dew (晨露微光)
 * - 09:00 - 16:59: Daytime — realistic 75% sunny (晴朗树影) / 25% rainy (雨天积水)
 * - 17:00 - 18:59: Dusk (黄昏暮色)
 * - 19:00 - 04:59: Night (傍晚煤油灯)
 *
 * Supports an optional hidden URL preview param (e.g. `?weather=evening_lamp`) with zero UI clutter.
 */
export function resolveAutoWeatherPreset(daytimeChoice?: 'sunny' | 'rainy_wet', date = new Date()): WeatherPresetId {
  if (typeof window !== 'undefined') {
    const param = new URLSearchParams(window.location.search).get('weather');
    if (param && WEATHER_IDS.has(param)) {
      return param as WeatherPresetId;
    }
  }
  const hour = date.getHours();
  if (hour >= 5 && hour < 9) return 'morning_dew';
  if (hour >= 9 && hour < 17) {
    if (daytimeChoice) return daytimeChoice;
    return Math.random() < 0.75 ? 'sunny' : 'rainy_wet';
  }
  if (hour >= 17 && hour < 19) return 'dusk';
  return 'evening_lamp';
}
