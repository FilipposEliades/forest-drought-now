"""
make_now.py  -  "Forests in the last 7 days", the map the Forest Drought website opens on.

Runs by itself every morning on GitHub (.github/workflows/daily.yml); no server is needed.
It reads ERA5-Land from Google Earth Engine with the project's service account and writes:
    docs/now.png    4320 x 1633 pixels on the website's map grid (1/12 degree, top edge 78.0833 N,
                    left edge 180 W, the same grid as map/y0-y5.webp); grey value = class x 60,
                    255 = no data
    docs/now.json   the 7 days, when it was made, and what the classes mean
    docs/archive/   the last 60 maps
GitHub Pages serves the docs folder, and the website reads it from there.

For the newest 7 days that ERA5-Land has (about 5 days behind), every land cell gets:
    0  normal
    1  hot          7-day mean of the daily maximum temperature as high as in at most 6 of the
                    30 years 1991-2020 on the same days (hotter than in at least 24 of them)
    2  dry          soil water in the top metre (ERA5-Land layers 0-7, 7-28 and 28-100 cm, by
                    depth) as low as in at most 6 of those 30 years
    3  hot and dry  both
The same tests as the weekly check of the app (tools/area_watch.py, level 1). It is weather,
compared with normal; it has not been tested against tree die-off.

Needs two secrets (GitHub: Settings > Secrets and variables > Actions):
    EE_KEY_JSON   the whole content of the Earth Engine service-account key file (.json)
    EE_PROJECT    the Google Cloud project of Earth Engine
"""
import datetime
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ERA5D = 'ECMWF/ERA5_LAND/DAILY_AGGR'
BASE_YEARS = list(range(1991, 2021))
DAYS = 7
MOST_YEARS = 6
DW, DH, TOP = 4320, 1633, 78 + 1 / 12
STRIPS = 12                                    # requests side by side, each well inside Earth Engine's limits
KEEP = 60                                      # maps kept in docs/archive


def init_ee():
    import ee
    key = os.environ.get('EE_KEY_JSON', '').strip()
    project = os.environ.get('EE_PROJECT', '').strip()
    if not key or not project:
        sys.exit('The secrets EE_KEY_JSON and EE_PROJECT are missing (see ODIGIES_GITHUB.txt).')
    email = json.loads(key)['client_email']
    ee.Initialize(ee.ServiceAccountCredentials(email, key_data=key), project=project)
    return ee


def newest_week(ee):
    today = datetime.date.today()
    col = ee.ImageCollection(ERA5D).filterDate(str(today - datetime.timedelta(days=90)),
                                               str(today + datetime.timedelta(days=1)))
    last = ee.Date(col.aggregate_max('system:time_start')).format('YYYY-MM-dd').getInfo()
    end = datetime.date.fromisoformat(last)
    return end - datetime.timedelta(days=DAYS - 1), end


def same_day(y, d):
    try:
        return datetime.date(y, d.month, d.day)
    except ValueError:                          # 29 February
        return datetime.date(y, d.month, 28)


def week(ee, start):
    s = ee.Date(str(start))
    c = ee.ImageCollection(ERA5D).filterDate(s, s.advance(DAYS, 'day'))
    heat = c.select('temperature_2m_max').mean()
    soil = c.map(lambda i: i.expression('(7 * a + 21 * b + 72 * c) / 100', {
        'a': i.select('volumetric_soil_water_layer_1'),
        'b': i.select('volumetric_soil_water_layer_2'),
        'c': i.select('volumetric_soil_water_layer_3')})).mean()
    return heat, soil


def classes(ee, start):
    h_now, s_now = week(ee, start)
    n_hot, n_dry = ee.Image.constant(0), ee.Image.constant(0)
    for y in BASE_YEARS:
        h, s = week(ee, same_day(y, start))
        n_hot = n_hot.add(h.gte(h_now))
        n_dry = n_dry.add(s.lte(s_now))
    cls = n_hot.lte(MOST_YEARS).add(n_dry.lte(MOST_YEARS).multiply(2))
    cls = cls.updateMask(h_now.mask().And(s_now.mask()))
    return cls.unmask(255).toUint8().rename('c')


def fetch(ee, img):
    out = np.full((DH, DW), 255, np.uint8)
    w = DW // STRIPS
    for k in range(STRIPS):
        x0 = k * w
        width = DW - x0 if k == STRIPS - 1 else w
        grid = {'dimensions': {'width': width, 'height': DH},
                'affineTransform': {'scaleX': 1 / 12, 'shearX': 0, 'translateX': -180 + x0 / 12,
                                    'shearY': 0, 'scaleY': -1 / 12, 'translateY': TOP},
                'crsCode': 'EPSG:4326'}
        for attempt in range(4):
            try:
                a = ee.data.computePixels({'expression': img, 'fileFormat': 'NUMPY_NDARRAY', 'grid': grid})
                out[:, x0:x0 + width] = a['c']
                break
            except Exception as e:
                if attempt == 3:
                    raise
                print(f'  part {k + 1}: {e}; trying again in 30 s')
                time.sleep(30)
        print(f'  part {k + 1} of {STRIPS} done')
    return out


def main():
    from PIL import Image
    out = Path(sys.argv[1] if len(sys.argv) > 1 else 'docs')
    ee = init_ee()
    start, end = newest_week(ee)
    print(f'newest 7 days in ERA5-Land: {start} to {end}')
    old = out / 'now.json'
    if old.exists() and json.loads(old.read_text()).get('end') == str(end) and '--force' not in sys.argv:
        print('No new day in ERA5-Land since the last map; nothing to do.')
        return
    a = fetch(ee, classes(ee, start))
    land = a != 255
    if land.mean() < 0.15:
        sys.exit(f'Only {land.mean():.0%} of the map has data; not published.')
    share = {n: round(float((a[land] == v).mean() * 100), 1)
             for v, n in ((0, 'normal'), (1, 'hot'), (2, 'dry'), (3, 'hot_and_dry'))}
    print('share of land cells (%):', share)
    g = np.where(a == 255, 255, a * 60).astype(np.uint8)
    (out / 'archive').mkdir(parents=True, exist_ok=True)
    Image.fromarray(g, 'L').save(out / 'now.png', format='PNG')
    Image.fromarray(g, 'L').save(out / 'archive' / f'{end}.png', format='PNG')
    for f in sorted((out / 'archive').glob('*.png'))[:-KEEP]:
        f.unlink()
    info = {
        'start': str(start), 'end': str(end),
        'made': datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%MZ'),
        'classes': {'0': 'normal', '1': 'hot', '2': 'dry', '3': 'hot and dry', '255': 'no data'},
        'png': 'grey value = class x 60; 255 = no data',
        'hot': '7-day mean of the daily maximum temperature as high as in at most 6 of the 30 years '
               '1991-2020 on the same days (ERA5-Land)',
        'dry': 'soil water 0-100 cm as low as in at most 6 of the 30 years 1991-2020 on the same days (ERA5-Land)',
        'grid': '1/12 degree, 4320 x 1633, top edge 78.0833 N, left edge 180 W',
        'source': 'ERA5-Land (Copernicus Climate Change Service, ECMWF), through Google Earth Engine',
        'share_of_land_percent': share,
    }
    old.write_text(json.dumps(info, indent=1), encoding='utf-8')
    print('written:', out / 'now.png', old)


if __name__ == '__main__':
    main()
