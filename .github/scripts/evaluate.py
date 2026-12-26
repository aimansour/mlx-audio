"""Run the original and proposed aligners on the same decoder and timestamp heads."""
import os, platform, importlib.util, time, json
from pathlib import Path
import numpy as np
import mlx.core as mx
from mlx_audio.stt import load
from mlx_audio.stt.models.cohere_asr_v2 import alignment
from mlx_audio.stt.utils import load_audio
from huggingface_hub import snapshot_download, hf_hub_download

mx.set_default_device(mx.cpu)
print(platform.platform(), mx.default_device())
source = Path(os.environ.get("BASE_ALIGN", "original_alignment.py"))
spec = importlib.util.spec_from_file_location(alignment.__package__+".original_alignment", source)
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
model_id = "CohereLabs/cohere-transcribe-2.0"
rev = "e7a14c47621a0b2f905fe22e42f601ac0e218201"
nano = os.environ["SIZE"] == "nano"
weights = model_id + ("-nano" if nano else "")
revision = "d99838e261282b5198596c33d7a106ca66230ff0" if nano else rev
outdir=Path("evidence-"+os.environ["SIZE"])
outdir.mkdir(exist_ok=True)
def attempt(f,*args,**kwargs):
    for i in range(4):
        try:
            return f(*args,**kwargs)
        except Exception as e:
            if i == 3: raise
            print("Retrying",type(e).__name__,str(e)[:100])
            time.sleep(10*(i+1))
directory=attempt(snapshot_download,weights,revision=revision,allow_patterns=["model.safetensors","*.json","*.jinja"],ignore_patterns=["tests/*"])
model=load(directory)
if os.environ.get("USE_FLOAT") == "1":
    model.set_dtype(mx.float32)
    mx.eval(model.parameters())
    mx.clear_cache()
print(weights,revision,model.model["encoder"].subsampler.layers[0].weight.dtype)
align=alignment.ReferenceAligner.align_across
records=[]
def compare(self,text,language,chunks):
    ref=base.ReferenceAligner(self.tokenizer,self.window,self.penalty,self.min_duration,self.subsampling_factor,self.hop_duration,self.alignment_tokenizer)
    start=time.monotonic()
    old=ref.align_across(text,language,chunks)
    middle=time.monotonic()
    new=align(self,text,language,chunks)
    end=time.monotonic()
    assert not old[1] and not old[2] and old[1:]==new[1:], (case,old[1:],new[1:])
    assert old[0] and [w for w,s,e in old[0]]==[w for w,s,e in new[0]]
    assert all(0<=s<e for _,s,e in new[0])
    assert all(w[2]<=v[1]+1e-6 for w,v in zip(new[0],new[0][1:]))
    changes=[(j,p[0],p[1:],q[1:]) for j,(p,q) in enumerate(zip(old[0],new[0])) if p!=q]
    records.append(dict(case=case,language=language,words=len(old[0]),changes=changes,
                        original=old[0],updated=new[0],ms=[1e3*(middle-start),1e3*(end-middle)]))
    if len(chunks)==1:
        c=chunks[0]
        words,labels,n=self._alignment_targets(c["text"],language)
        cols=np.unique(labels+[self.blank])
        np.savez_compressed(outdir/(case+".npz"),cols=cols,ctc=c["ctc"][:,cols],boundary=c["boundary"],
            length=c["length"],text=c["text"],timed=json.dumps(old[0]),rms=c["frame_rms"])
    return new
alignment.ReferenceAligner.align_across=compare
x=np.array(load_audio("cohere-arabic-timing.wav",sr=16000))
assert len(x)==31*16000
muted=x.copy()
muted[40800:64800]=0
def controls():
    for name, language, positions, lengths in (
        ("ar_eg-1795__row_000336", "ar", (26880,27829,35483,42552), (320,480,960)),
        ("ar_eg-1795__row_000336", "ar", (279040,281600,284160), (1600,3200)),
        ("pl_pl-1735__row_000378", "pl", (317440,318720,320000), (1600,3200)),
        ("vi_vn-1813__row_000347", "vi", (74880,79040,81920), (500,1500,4000)),
    ):
        filename=attempt(hf_hub_download,model_id,filename=f"tests/audio/{name}.wav",revision=rev)
        x=np.array(load_audio(filename,sr=16000))
        for position in positions:
            for ms in lengths:
                signal=np.r_[x[:position],np.zeros(ms*16,np.float32),x[position:]]
                yield f"{language}-gap-{position}-{ms}",language,signal
    name="pt_br-1829__row_000739"
    filename=attempt(hf_hub_download,model_id,filename=f"tests/audio/{name}.wav",revision=rev)
    x=np.array(load_audio(filename,sr=16000))[:84800]
    yield 'portuguese','pt',x
    for k in (0.25,0.5,1.0):
        signal=np.r_[k*x[:26560],np.zeros(64000-26560,np.float32),x]
        yield f"partial-{k}",'pt',signal


def samples():
    if os.environ.get("SHARD","0")=="0":
        yield "original","ar",x
        yield "muted","ar",muted
        yield "cropped","ar",x[192000:]
        yield "internal","ar",np.r_[x[374400:430880],x[:291840]]
        yield "tail","ar",np.r_[x[192000:287680],x[66400:197920],x[37600:69280]]
    if os.environ.get("SAMPLE_ONLY")=="1":
        return
    rows=Path("suite.tsv").read_text().splitlines()
    assert len(rows)==28 and len({s.split()[1] for s in rows})==14
    for line in rows[int(os.environ.get("SHARD","0"))::int(os.environ.get("SHARDS","1"))]:
        name,lang=line.split()
        filename=attempt(hf_hub_download,model_id,filename=f"tests/audio/{name}.wav",revision=rev)
        yield name,lang,np.array(load_audio(filename,sr=16000))
    if platform.system() == "Linux":
        for i,item in enumerate(controls()):
            if i%int(os.environ.get('SHARDS','1')) == int(os.environ.get('SHARD','0')):
                yield item

for case,language,signal in samples():
    start=time.monotonic()
    print("Running",case,language,len(signal)/16000)
    count=len(records)
    result=model.generate(signal,language=language,transcript_mode="verbatim",word_timestamps=True)
    assert not result.alignment_error and not result.unaligned_words and len(records)==count+1
    words=[w for seg in result.segments for w in seg["words"]]
    row=records[-1]
    assert [w["word"] for w in words]==[w for w,s,e in row["original"]]
    row["text"]=result.text
    row["elapsed"]=time.monotonic()-start
    print(case,round(row["elapsed"],2),"sec",len(words),"words",row["changes"],"first",words[0])
    (outdir/"report.json").write_text(json.dumps(records,ensure_ascii=False,indent=2))
    if case=="original":
        assert words[0]["word"]=="هتدور" and abs(words[0]["start"]-12.93)<.15
        assert all(i==0 for i,*_ in row["changes"])
    if case in ("muted","cropped"):
        assert abs(words[0]["start"]+(12 if case=="cropped" else 0)-12.93)<.15
    if case == "original":
        assert abs(words[0]['start']-12.93)<.02 and len(words)==46
        assert row["original"][0][2]==row["updated"][0][2]
    elif case=="internal":
        assert abs(words[9]["start"]-16.46)<.02 and all(i==9 for i,*_ in row["changes"])
    elif case=="tail":
        assert abs(words[-1]["end"]-5.69)<.03 and all(i==len(words)-1 for i,*_ in row["changes"])
    else:
        assert not row["changes"], (case,row["changes"])
print("Measured",len(records),"recordings",sum(r["words"] for r in records),"words",sum(len(r["changes"]) for r in records),"changes")

