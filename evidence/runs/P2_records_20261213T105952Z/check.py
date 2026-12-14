"""Read-only campaign inventory. Run from server root with manuscript path."""
import csv
import hashlib
import json
import os
from pathlib import Path
import sys

from nptdms import TdmsFile
import openpyxl
import pymupdf

root = Path(sys.argv[1])
out = Path(__file__).parent
data = Path('data')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def write(name, columns, records):
    with (out / name).open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(columns.split())
        writer.writerows(records)


pins = json.loads((root / 'research/handoffs/TASK_003_INPUTS.json').read_text())['jobs']['records']
for path, pin in pins.items():
    assert digest(root / path) == pin['sha256']
paths = {Path(p).name: root / p for p in pins}
passes = rows(paths['passes.csv'])
disputed = rows(paths['disputed.csv'])
keys = [f'{i//20+1}-{i%20+1:02}' for i in range(320)]
assert [p['pass_key'] for p in passes] == keys
assert [p['pass_key'] for p in passes if not p['measured_ra_um']] == ['1-01']
index = Path('manifests/paper/p2/cohort_manifest.csv')
cohort = rows(index)
assert len(cohort) == 319
raw = data / 'surface roughness.csv'
ra = rows(raw)
assert len(ra) == 320 and list(ra[0]) == ['平均值']
book = data / 'parameters.xlsx'
sheet, = openpyxl.load_workbook(book).worksheets
assert (sheet.max_row, sheet.max_column) == (17, 4)
settings = {i: tuple(int(v.split()[0]) for v in values)
            for i, *values in list(sheet.values)[1:]}
assert sorted(settings) == list(range(1, 17))
report, = data.glob('*.pdf')
doc = pymupdf.open(report)
assert not doc.embfile_names()
pages = [p.get_text() for p in doc]
assert '400mm' in pages[63] and '214mm' in pages[63]
assert '随机选取5' in pages[64] and '356A44' in pages[30]
lines = [line.strip() for line in pages[65].splitlines()]
printed = {}
for n in [*range(1, 5), *range(158, 163), *range(316, 321)]:
    start = lines.index(str(n), lines.index('Ra/μm') + 1)
    printed[n] = (tuple(map(int, lines[start+1:start+4])), lines[start+4])
meta = data / 'AE meta.txt'
assert '窄频' in meta.read_text() and '宽频' in meta.read_text()


def fail(error):
    raise error


files = {str((Path(folder) / name).relative_to(data))
         for folder, _, names in os.walk(data, onerror=fail) for name in names}
expected = {x.name for x in (book, raw, report, meta)}
for key in keys:
    expected.update([f'Vibration/{key}/Test_Data.tdms{s}' for s in ('', '_index')])
    expected.add(f'AE/{key}-0.txt')
assert {x for x in files if not x.startswith('intermediate/')} == expected
assert files == expected
channels = ['X轴振动', 'Y轴振动', 'Z轴振动', 'AI3', 'U相电流', 'V相电流', 'W相电流', 'AI7', '有效值电流']
links = []
conflicts = []
for n, (key, p, r) in enumerate(zip(keys, passes, ra), 1):
    path = data / 'Vibration' / key / 'Test_Data.tdms'
    t = TdmsFile.read_metadata(path)
    group, = t.groups()
    assert t.properties == {'name': 'Test_Data'} and group.name == 'DAQData' and not group.properties
    assert [c.name for c in group.channels()] == channels
    ticks = set()
    for c in group.channels():
        hdr = c.properties
        assert set(hdr) == {'wf_start_time','wf_start_offset','wf_increment','wf_samples'}
        ticks.add((str(hdr['wf_start_time']), hdr['wf_start_offset'], hdr['wf_increment']))
    tick, = ticks
    assert tick[1:] == (0, 1/51200)
    value = float(r['平均值'])
    if n > 1:
        row = cohort[n-2]
        assert int(row['source_index']) == n-1 and row['raw_tdms_path'] == str(path)
        assert abs(float(row['measured_ra_um']) - value) < 1e-6
        assert abs(float(p['measured_ra_um']) - value) < 1e-6
    block = int(p['block_id'])
    assert settings[block] == tuple(float(p[k]) for k in ('wheel','rpm','depth'))
    status = 'excluded' if n == 1 else 'ambiguous'
    params, printed_ra = printed.get(n, (('', '', ''), ''))
    if printed_ra:
        assert abs(float(printed_ra) - value) < 1e-6
        if params != settings[block]:
            status = 'contradictory'
            conflicts.append(n)
            d = disputed[len(conflicts)-1]
            assert d['pass_key'] == key and int(d['row']) == n
            assert params == tuple(float(d['printed_'+k]) for k in ('wheel','rpm','depth'))
    links.append(['RA PDF PASS', n, key, p['sha256'], block, p['measured_ra_um'],
                  'unknown','unknown','unknown','unknown','perpendicular to grinding (protocol)',
                  'um',status,*params,printed_ra])
assert conflicts == list(range(158,163)) and len(disputed) == 5
print('validated', len(links), len(files), conflicts)
write('linkage.csv', 'source_ids row pass_key recording_sha256 archive_block archive_ra_um specimen_id run_id pass_id position direction units match_status printed_wheel_m_s printed_rpm printed_depth_um printed_ra_um', links)

setup = [['BOOK', b, 'design', q, v, u, 'nominal', 'unknown']
         for b, params in settings.items()
         for q, v, u in zip(('wheel speed','ring speed','depth'), params, ('m/s','r/min','μm'))]
for q, v in [('wheel diameter',400),('ring outer diameter',214)]:
    setup.append(['PDF','campaign','Table 5-1',q,v,'mm','nominal','unknown'])
write('setup.csv', 'source_id run event quantity value units status drawing_revision', setup)
shafts = ['wheel','workpiece']
write('shaft_reference.csv',
      'source_ids shaft channel pulses_per_turn angular_origin time_units increment offset gaps event_id shared_clock',
      [['TDMS GAP AE', shaft, 'unknown','unknown','unknown','s', 1/51200, 0,
        'unknown','unknown','unknown'] for shaft in shafts])
write('fixture_transfer.csv',
      'source_ids assembly input_location input_direction sensor_location sensor_axes grid magnitude phase units calibration_id',
      [['PDF TDMS','electromagnetic centerless fixture','unknown','unknown','fixture near ring',
        'XYZ labels only','unknown','unknown','unknown','unknown','unknown']])

ledger = []


def add(family, sid, state, checks, coverage, units, path, limit, extract=''):
    if path == report:
        archive, locator = 'campaign', '*.pdf'
    elif path in paths.values():
        archive, locator = 'dispatch', path.relative_to(root)
    elif path == index:
        archive, locator = 'server', path
    else:
        archive, locator = 'campaign', path.relative_to(data)
    ledger.append([family,sid,state,checks,coverage,units,archive,locator,
                   digest(path) if path.is_file() else '',limit,extract])


link = 'linkage.csv'
add('linkage','PASS','present','keys and stored hashes','320 recordings','um',paths['passes.csv'],'archive order only',link)
add('linkage','AUDIT','present','prior metadata and hash audit','320 recordings','um',paths['README.md'],'no independent key',link)
add('linkage','DISPUTE','present','printed settings vs grouping','158-162','m/s rpm um',paths['disputed.csv'],'five conflicts retained',link)
add('linkage','INDEX','partial','paths and means','319 paired rows','um',index,'derived pairing only',link)
add('linkage','RA','partial','all fields and values','320 means','implicit um per PDF',raw,'no specimen or pass IDs',link)
add('linkage','PDF','partial','pp. 33 and 64-66','14 examples','um',report,'protocol and serial rows only',link)
add('setup','BOOK','partial','sheet dimensions and settings','16 design rows','m/s r/min μm',book,'no executed pass log','setup.csv')
add('setup','PDF','partial','pp. 26-31 and 64-65','fixture diagrams and dimensions','mm',report,'no revision or stock history','setup.csv')
add('fixture','PDF','partial','pp. 26-34 and 65','mount and simulation','unknown',report,'no measured loaded response','fixture_transfer.csv')
for shaft in shafts:
    output = 'shaft_reference.csv'
    add(shaft,'GAP','present','prior timing review','both shafts','unknown',paths['rotation_gaps.md'],'no validated phase',output)
    add(shaft,'TDMS','partial','nine channel headers per file and index names','320 recordings','s',data/'Vibration',
        'relative timing only. Recording hashes in linkage.csv',output)
    add(shaft,'AE','partial','column definitions and 320 AE filenames','narrow and wide bands','unknown',meta,
        'no trigger or offset. Digest covers note only',output)
for family, missing in [('linkage','keyed profilometer export or measurement log'),
                        ('wheel','wheel index, encoder or wiring and trigger map'),
                        ('workpiece','ring index, encoder or wiring and trigger map'),
                        ('setup','dressing, mounting, actual infeed, stock or revisioned section drawing'),
                        ('fixture','impact or shaker test, axis map or calibration record')]:
    add(family,'CAT','unavailable','recursive inventory and source review','964 files','unknown',data,
        'No independent '+missing+' found')
    add(family,'EXT','unknown','outside accessible archive','unexamined','unknown',data,
        'No external machine, instrument or laboratory archive supplied')
    ledger[-1][6:8] = ['external','unknown']
write('availability.csv',
      'family source_id status records_checked coverage units archive locator sha256 limitation extract',ledger)
print('ledger rows',len(ledger))
