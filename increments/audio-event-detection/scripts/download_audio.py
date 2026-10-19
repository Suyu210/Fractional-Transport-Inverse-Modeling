"""Download the pinned public audio archive with verified HTTP byte ranges."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib, json, shutil, time, urllib.request
ROOT=Path(__file__).resolve().parents[1]
meta=json.loads((ROOT/'data/raw/zenodo_record.json').read_text(encoding='utf-8'))
item=next(x for x in meta['files'] if x['key']=='development_audio.zip')
raw=ROOT/'data/raw'; dest=raw/item['key']; parts=raw/'audio_parts'; parts.mkdir(exist_ok=True)
manifest=parts/'ranges.json'
if not manifest.exists():
    old=dest.with_name(dest.name+'.part'); prefix=old.stat().st_size if old.exists() else 0
    if prefix: shutil.copyfile(old,parts/'000.part')
    spans=[{'name':'000.part','start':0,'end':prefix-1}] if prefix else []
    start=prefix; idx=len(spans)
    while start<item['size']:
        end=min(start+64*2**20,item['size'])-1
        spans.append({'name':f'{idx:03}.part','start':start,'end':end}); start=end+1; idx+=1
    manifest.write_text(json.dumps(spans,indent=2),encoding='utf-8')
spans=json.loads(manifest.read_text())
def get(span):
    target=parts/span['name']; size=span['end']-span['start']+1
    if target.exists() and target.stat().st_size==size: return size
    req=urllib.request.Request('https://zenodo.org/records/7244360/files/development_audio.zip?download=1',headers={'Range':f"bytes={span['start']}-{span['end']}",'User-Agent':'FractionalAudioMemory/0.1'})
    with urllib.request.urlopen(req,timeout=90) as response:
        assert response.status==206, 'Server ignored range'
        assert response.headers['Content-Range']==f"bytes {span['start']}-{span['end']}/{item['size']}"
        with target.open('wb') as stream:
            while chunk:=response.read(2**16): stream.write(chunk)
    assert target.stat().st_size==size, 'Incomplete range'
    return size
start=time.monotonic(); done=0
with ThreadPoolExecutor(max_workers=4) as pool:
    for future in as_completed([pool.submit(get,s) for s in spans]):
        done+=future.result(); print(f'{done/1e6:.0f} MB verified-size ranges ({100*done/item["size"]:.1f}%), {time.monotonic()-start:.0f} s',flush=True)
h=hashlib.md5(); assembled=dest.with_name(dest.name+'.assembled')
with assembled.open('wb') as out:
    for span in spans:
        with (parts/span['name']).open('rb') as stream:
            while chunk:=stream.read(2**22): h.update(chunk); out.write(chunk)
assert h.hexdigest()==item['checksum'].split(':')[1], 'Official MD5 mismatch'
assembled.replace(dest)
print('Full archive verified:',h.hexdigest(),flush=True)
# Range files are retained until an explicit cleanup; fetching script verifies ZIP CRC and extracts.
