import os, platform, time, json
from pathlib import Path
import mlx.core as mx
mx.set_default_device(mx.cpu)
from huggingface_hub import snapshot_download
from mlx_audio.stt import load
from mlx_audio.stt.models.cohere_asr_v2.alignment import ReferenceAligner
import numpy as np
from mlx_audio.stt.utils import load_audio
print(platform.platform(), mx.default_device(), flush=True)
nano = os.environ['SIZE']=='nano'
model_id='CohereLabs/cohere-transcribe-2.0'+('-nano' if nano else '')
rev='d99838e261282b5198596c33d7a106ca66230ff0' if nano else 'e7a14c47621a0b2f905fe22e42f601ac0e218201'
directory=snapshot_download(model_id, revision=rev, allow_patterns=['model.safetensors','*.json','*.jinja'], ignore_patterns=['tests/*'])
model=load(directory)
print(model_id,rev,model.model['encoder'].subsampler.layers[0].weight.dtype, flush=True)
x=np.array(load_audio('cohere-arabic-timing.wav',sr=16000))
assert len(x)==31*16000
silenced=x.copy()
silenced[40800:64800]=0
old=ReferenceAligner.align_across
def trace(self, text, language, chunks):
    out=old(self,text,language,chunks)
    if len(chunks)==1:
        c=chunks[0]
        words,labels,n=self._alignment_targets(c["text"],language)
        spans,err=self._align_row_spans(labels,n,c['ctc'],c['length'])
        if spans:
            print('quiet runs >= 1s:', [(s,e) for s,e in c["edge_silence_spans"] if e-s>=1])
            k=0
            for i,(word,ids) in enumerate(words):
                seg=spans[k:k+len(ids)]
                k+=len(ids)
                if i==0 or any(b[0]-a[1]>2*self.window for a,b in zip(seg,seg[1:])):
                    print('CTC spans in 10 ms frames:',i,word,ids,seg)
            cols=np.unique(labels+[self.blank])
            np.savez_compressed('timing/'+case,cols=cols,ctc=c['ctc'][:,cols],boundary=c['boundary'],length=c['length'],text=c['text'],timed=json.dumps(out[0]),rms=c['frame_rms'])
    return out
ReferenceAligner.align_across=trace
Path('timing').mkdir(exist_ok=True)
for case,signal in [('original',x),('muted',silenced),('cropped',x[12*16000:]),('internal',np.r_[x[374400:430880],x[:291840]]),('tail',np.r_[x[192000:287680],x[66400:197920],x[37600:69280]])]:
    print(case,len(signal)/16000,flush=True)
    t=time.monotonic()
    result=model.generate(signal, language='ar',transcript_mode='verbatim',word_timestamps=True)
    words=result.segments[0]['words']
    print('seconds',round(time.monotonic()-t,2),'words',len(words),'first',words[:1],'last',words[-1:],'long',[w for w in words if w['end']-w['start']>1.4],result.alignment_error,flush=True)
    assert words and not result.unaligned_words and not result.alignment_error
