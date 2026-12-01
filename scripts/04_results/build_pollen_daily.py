"""
build_pollen_daily.py -- the pollen input for the pollen runs (multi_loop_forward POLLEN_MODE) and the figures.

Reads the NAB counts and stations, keeps total pollen, maps each station to its county (FIPS_MAPPING), and keeps the
stations with observed counts on at least MIN_COVERAGE of the days in EVERY year from START_YEAR to END_YEAR.
Where a county has more than one such station (e.g. San Antonio (2) and (3)), the one with the highest coverage is
used; stations are not mixed, since their sampling differs.

Missing days are left missing (never set to 0): no count is not the same as no pollen. multi_loop_forward fills gaps
of up to POLLEN_MAX_GAP days (weekends) and scores every input set on the days where pollen is available.

Run from the outputs/ folder of the repo; it writes data/pollen_daily.csv, which multi_loop_forward (pollen batch)
and make_rnr_figures read:
    cd outputs && python ../scripts/04_results/build_pollen_daily.py
Needs the NAB counts (data/df_pollen_count.csv, data/df_pollen_station.csv), which are not in the repository.
Writes pollen_daily.csv (datetime, FIPS, pollen) and pollen_stations_used.csv (coverage per station and year).
"""
import pandas as pd

POLLEN_COUNT = '../data/df_pollen_count.csv'
POLLEN_STATION = '../data/df_pollen_station.csv'
OUT = '../data/pollen_daily.csv'
OUT_STATIONS = '../data/pollen_stations_used.csv'
START_YEAR, END_YEAR = 2017, 2022          # training start to end of holdout, as in multi_loop_forward
MIN_COVERAGE = 0.57
GROUP = 'pollen'                           # the 'group' value for total pollen (case ignored)
EXPECTED_STATIONS = 10                     # only a check: a message is printed if a different number is found

# Station -> county FIPS. Keys are 'City, ST'; stations are matched on 'city, state' if the station file has a state
# column, otherwise on the city part alone.
FIPS_MAPPING = {
    'San Antonio (2), TX': 48029, 'San Antonio (3), TX': 48029, 'Flower Mound, TX': 48121,
    'College Station, TX': 48041, 'Carrolton, TX': 48121, 'Midland, TX': 48329, 'Waco, TX': 48309,
    'Houston (Station 2), TX': 48201, 'Georgetown, TX': 48453,
    'Tulsa, OK': 40143, 'Oklahoma City, OK': 40109, 'Oklahoma City (Station 3), OK': 40109,
    'San Diego (Station 2), CA': 6073, 'La Jolla, CA': 6073, 'San Jose, CA': 6085, 'Walnut Creek, CA': 6013,
    'Roseville, CA': 6061, 'Stockton, CA': 6077, 'Napa, CA': 6055,
    'Las Vegas, NV': 32003, 'Reno, NV': 32031,
    'Louisville, KY': 21111, 'Northern Kentucky/Cincinnati Metro, KY': 21015, 'Lexington (Station 2), KY': 21067,
    'Lexington, KY': 21067,
    'Springfield, NJ': 34039, 'Mount Laurel, NJ': 34005,
    'Rogers, AR': 5007, 'Little Rock, AR': 5119,
    'Marietta, GA': 13067, 'Savannah, GA': 13051,
    'Berkeley, MO': 29189, 'Kansas City, MO': 29095, 'Springfield, MO': 29077,
    'Miami, FL': 12086, 'Sarasota, FL': 12115, 'Tampa, FL': 12057, 'Jacksonville, FL': 12031,
    'Silver Spring, MD': 24031, 'Baltimore, MD': 24510,
    'Dayton, OH': 39113, 'Sylvania, OH': 39095, 'Findlay, OH': 39063,
    'Charleston (Station 1), SC': 45019, 'Charleston (Station 2), SC': 45019, 'Greenville, SC': 45045,
    'Birmingham, AL': 1073, 'Oxford, AL': 1015,
    'Eugene, OR': 41039, 'Portland, OR': 41051,
    #'San Juan, PR': 72127, 
    'Caguas, PR': 72025,
    'Seattle, WA': 53033, 'Vancouver, WA': 53011,
    'New Orleans, LA': 22071,
    'Charlotte, NC': 37119, 'Asheville, NC': 37021,
    'Pueblo, CO': 8101, 'Colorado Springs (Station 2), CO': 8041, 'Colorado Springs, CO': 8041, 'Denver, CO': 8031,
    'Papillion, NE': 31055, 'Draper, UT': 49035, 'New Castle, DE': 10003,
    'Armonk, NY': 36119, 'Rochester, NY': 36055, 'Olean, NY': 36009, 'New York, NY': 36061,
    'Philadelphia, PA': 42101, 'Monroeville (Pittsburgh), PA': 42003, 'York, PA': 42133, 'Erie, PA': 42049,
    'Twin Falls, ID': 16083, "Coeur d'Alene, ID": 16055, 'Boise, ID': 16001,
    'Knoxville, TN': 47093, 'Minneapolis, MN': 27053,
    'Madison, WI': 55025, 'La Crosse, WI': 55063, 'Milwaukee, WI': 55079,
    'Waterbury, CT': 9007, 'St. Clair Shores, MI': 26099, 'Missoula, MT': 30063, 'Scottsdale, AZ': 4013,
    'Melrose Park, IL': 17031,
}


def station_fips(st):
    """FIPS for each station row, from 'city, state' or the city alone."""
    by_full = {k.strip().lower(): v for k, v in FIPS_MAPPING.items()}
    city_only = {}
    for k, v in FIPS_MAPPING.items():
        city_only.setdefault(k.rsplit(',', 1)[0].strip().lower(), set()).add(v)
    state_col = next((c for c in st.columns if c.lower() in ('state', 'st', 'state_code')), None)
    out = []
    for _, r in st.iterrows():
        city = str(r['city']).strip()
        f = by_full.get(f"{city}, {r[state_col]}".lower()) if state_col else None
        if f is None:
            f = by_full.get(city.lower())                       # the city field may already include the state
        if f is None and len(city_only.get(city.lower(), ())) == 1:
            f = next(iter(city_only[city.lower()]))
        out.append(f)
    return pd.Series(out, index=st.index, dtype='Int64')


def main():
    cnt = pd.read_csv(POLLEN_COUNT)
    st = pd.read_csv(POLLEN_STATION)
    st['FIPS'] = station_fips(st)
    unmapped = st.loc[st['FIPS'].isna(), 'city'].tolist()
    d = cnt.merge(st[['id', 'city', 'FIPS']], left_on='stationid', right_on='id', how='left')
    d = d[d['group'].astype(str).str.lower() == GROUP].dropna(subset=['stationid', 'FIPS', 'count'])
    d['date'] = pd.to_datetime(d['date'])
    d = d[d['date'].dt.year.between(START_YEAR, END_YEAR)]
    dup = d.duplicated(['stationid', 'date']).sum()
    if dup:
        print(f'note: {dup} station-days have more than one {GROUP} row; their counts are summed')
    d = d.groupby(['stationid', 'city', 'FIPS', 'date'], as_index=False)['count'].sum()

    # Coverage: observed days / days in the year, for every station and year
    days = d.groupby(['stationid', 'city', 'FIPS', d['date'].dt.year.rename('year')])['date'].nunique()
    year_len = days.index.get_level_values('year').map(lambda y: 366 if pd.Timestamp(y, 12, 31).dayofyear == 366
                                                       else 365)
    cov = (days / year_len.values).unstack('year').reindex(columns=range(START_YEAR, END_YEAR + 1)).fillna(0)
    cov['min'], cov['mean'] = cov.min(axis=1), cov.mean(axis=1)
    ok = cov[cov['min'] >= MIN_COVERAGE].reset_index()
    best = ok.sort_values('mean', ascending=False).drop_duplicates('FIPS')      # one station per county
    best.to_csv(OUT_STATIONS, index=False)
    out = d.merge(best[['stationid']], on='stationid')[['date', 'FIPS', 'count']]
    out.columns = ['datetime', 'FIPS', 'pollen']
    out.sort_values(['FIPS', 'datetime']).to_csv(OUT, index=False)

    print(f'{len(ok)} stations with >= {MIN_COVERAGE:.0%} coverage in every year {START_YEAR}-{END_YEAR}; '
          f'{len(best)} counties after keeping one station per county:')
    print(best[['city', 'FIPS', 'min', 'mean']].round(3).to_string(index=False))
    if len(best) != EXPECTED_STATIONS:
        print(f'note: expected {EXPECTED_STATIONS} counties, found {len(best)}')
    if unmapped:
        print(f'stations with no FIPS in the mapping (ignored): {unmapped}')
    print(f'wrote {OUT} ({len(out):,} rows) and {OUT_STATIONS}')


if __name__ == '__main__':
    main()