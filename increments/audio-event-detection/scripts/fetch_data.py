from pathlib import Path
import argparse, hashlib, json, time, urllib.request, zipfile
ROOT = Path(__file__).resolve().parents[1]
p = argparse.ArgumentParser(); p.add_argument('--audio', action='store_true'); args = p.parse_args()
record_path = ROOT/'data/raw/zenodo_record.json'
record_path.parent.mkdir(parents=True, exist_ok=True)
if not record_path.exists():
    with urllib.request.urlopen('https://zenodo.org/api/records/7244360', timeout=60) as response:
        metadata = json.load(response)
    record_path.write_text(json.dumps(metadata, indent=2), encoding='utf-8')
record = json.loads(record_path.read_text(encoding='utf-8'))
for item in record['files']:
    if (item['key'] == 'development_audio.zip') != args.audio: continue
    dest = ROOT/'data/raw'/item['key']
    if not dest.exists():
        req = urllib.request.Request(item['links']['self'], headers={'User-Agent':'FractionalAudioMemory/0.1'})
        partial = dest.with_name(dest.name + '.part')
        count = 0; last = time.monotonic(); start = last
        print('Downloading', item['key'], item['size'], flush=True)
        with urllib.request.urlopen(req, timeout=60) as response, partial.open('wb') as stream:
            while chunk := response.read(2**20):
                stream.write(chunk); count += len(chunk)
                if time.monotonic()-last > 15:
                    print(round(count/1e6), 'MB', round(count/item['size']*100,1), '%', flush=True); last=time.monotonic()
        partial.replace(dest)
        print('Downloaded seconds', round(time.monotonic()-start,1), flush=True)
    h = hashlib.md5()
    with dest.open('rb') as stream:
        for chunk in iter(lambda: stream.read(2**22), b''): h.update(chunk)
    assert h.hexdigest() == item['checksum'].split(':')[1], (dest, 'checksum mismatch')
    print('Verified MD5', dest.name, h.hexdigest(), flush=True)
    if dest.suffix == '.zip':
        target = (ROOT/'data/raw'/dest.stem).resolve()
        with zipfile.ZipFile(dest) as archive:
            assert archive.testzip() is None, 'ZIP CRC failure'
            for member in archive.infolist():
                resolved = (target/member.filename).resolve()
                assert resolved.is_relative_to(target), 'Unsafe archive path'
            archive.extractall(target)
        print('Extracted', target, flush=True)
