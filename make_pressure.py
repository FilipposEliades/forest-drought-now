"""
make_pressure.py  -  "Drought pressure on forests, last 6 months", the main map of the Forest Drought website.

Runs with make_now.py every morning on GitHub (.github/workflows/daily.yml), and makes a new map
only when ERA5-Land has added a month (about two weeks after the month ends).

For the newest 6 complete months, every land cell of the website's map grid gets:
    0  no pressure
    1  dry               rain minus potential evaporation over the 6 months as low as in at most 5
                         of the 30 years 1991-2020 (about SPEI -1.0)
    2  hot and dry       dry, and the last 3 of those months as warm as in at most 10 of the 30
                         years (warmer than two thirds of them)
    3  hot and very dry  as low as in at most 3 of the 30 years (about SPEI -1.3), and warm
This follows the hot-drought test of the website's yearly map (hot, and SPEI at or below -1.0 /
-1.3), but from ERA5-Land months; this monthly version has not itself been tested against die-off.

Data: ERA5-Land monthly aggregates in Google Earth Engine (ECMWF/ERA5_LAND/MONTHLY_AGGR):
total_precipitation_sum, potential_evaporation_sum (ECMWF sign: evaporation is negative) and
temperature_2m (monthly mean).

Writes docs/pressure.png (grey value = class x 60, 255 = no data, same grid as now.png),
docs/pressure.json, and docs/archive_pressure/<YYYY-MM>.png.
"""
import datetime
import json
import sys
from pathlib import Path

import numpy as np

import make_now as N

ERA5M = 'ECMWF/ERA5_LAND/MONTHLY_AGGR'
MONTHS = 6
HEAT_MONTHS = 3
DRY_YEARS = 5
VERY_DRY_YEARS = 3
HOT_YEARS = 10


def add_months(d, k):
    m = d.month - 1 + k
    return datetime.date(d.year + m // 12, m % 12 + 1, 1)


def newest_month(ee):
    today = datetime.date.today()
    col = ee.ImageCollection(ERA5M).filterDate(str(today - datetime.timedelta(days=250)),
                                               str(today + datetime.timedelta(days=1)))
    last = ee.Date(col.aggregate_max('system:time_start')).format('YYYY-MM-dd').getInfo()
    d = datetime.date.fromisoformat(last)
    return datetime.date(d.year, d.month, 1)


def months(ee, last, n):
    return ee.ImageCollection(ERA5M).filterDate(str(add_months(last, -(n - 1))), str(add_months(last, 1)))


def balance(ee, last):
    """Rain minus potential evaporation over the MONTHS months ending with `last` (metres)."""
    def one(i):
        pet = i.select('potential_evaporation_sum').multiply(-1).max(0)
        return i.select('total_precipitation_sum').subtract(pet).rename('d')
    return months(ee, last, MONTHS).map(one).sum()


def heat(ee, last):
    return months(ee, last, HEAT_MONTHS).select('temperature_2m').mean()


def classes(ee, last):
    d_now, t_now = balance(ee, last), heat(ee, last)
    n_dry, n_hot = ee.Image.constant(0), ee.Image.constant(0)
    for y in N.BASE_YEARS:
        ly = datetime.date(y, last.month, 1)
        n_dry = n_dry.add(balance(ee, ly).lte(d_now))
        n_hot = n_hot.add(heat(ee, ly).gte(t_now))
    dry, very, hot = n_dry.lte(DRY_YEARS), n_dry.lte(VERY_DRY_YEARS), n_hot.lte(HOT_YEARS)
    cls = dry.add(dry.And(hot)).add(very.And(hot))
    cls = cls.updateMask(d_now.mask().And(t_now.mask()))
    return cls.unmask(255).toUint8().rename('c')


def main():
    from PIL import Image
    out = Path(sys.argv[1] if len(sys.argv) > 1 else 'docs')
    ee = N.init_ee()
    last = newest_month(ee)
    first = add_months(last, -(MONTHS - 1))
    print(f'newest 6 months in ERA5-Land: {first:%Y-%m} to {last:%Y-%m}')
    old = out / 'pressure.json'
    if old.exists() and json.loads(old.read_text()).get('last_month') == f'{last:%Y-%m}' and '--force' not in sys.argv:
        print('No new month in ERA5-Land since the last map; nothing to do.')
        return
    a = N.fetch(ee, classes(ee, last))
    land = a != 255
    if land.mean() < 0.15:
        sys.exit(f'Only {land.mean():.0%} of the map has data; not published.')
    share = {n: round(float((a[land] == v).mean() * 100), 1)
             for v, n in ((0, 'no_pressure'), (1, 'dry'), (2, 'hot_and_dry'), (3, 'hot_and_very_dry'))}
    print('share of land cells (%):', share)
    g = np.where(a == 255, 255, a * 60).astype(np.uint8)
    (out / 'archive_pressure').mkdir(parents=True, exist_ok=True)
    Image.fromarray(g, 'L').save(out / 'pressure.png', format='PNG')
    Image.fromarray(g, 'L').save(out / 'archive_pressure' / f'{last:%Y-%m}.png', format='PNG')
    info = {
        'first_month': f'{first:%Y-%m}', 'last_month': f'{last:%Y-%m}',
        'made': datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%MZ'),
        'classes': {'0': 'no pressure', '1': 'dry', '2': 'hot and dry', '3': 'hot and very dry', '255': 'no data'},
        'png': 'grey value = class x 60; 255 = no data',
        'dry': 'rain minus potential evaporation over the 6 months as low as in at most 5 of the 30 years '
               '1991-2020 (very dry: at most 3)',
        'hot': 'mean air temperature of the last 3 of the 6 months as high as in at most 10 of the 30 years',
        'grid': '1/12 degree, 4320 x 1633, top edge 78.0833 N, left edge 180 W',
        'source': 'ERA5-Land monthly aggregates (Copernicus Climate Change Service, ECMWF), through Google Earth Engine',
        'share_of_land_percent': share,
    }
    old.write_text(json.dumps(info, indent=1), encoding='utf-8')
    print('written:', out / 'pressure.png', old)


if __name__ == '__main__':
    main()
