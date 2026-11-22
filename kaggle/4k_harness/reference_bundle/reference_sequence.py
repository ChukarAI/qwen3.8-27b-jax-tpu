"""Offline fixed-token reference schedule with one checkpoint read per layer.

Runs the original HF decoder modules. Each layer processes prefill then every
known continuation token in order. This is valid for a fixed continuation,
not an autoregressive generation API. Tiny CPU/CUDA tests require bitwise
agreement with the standard token-major streamed reference.
"""
import contextlib
import torch
from transformers import DynamicCache
from transformers.masking_utils import create_causal_mask,create_recurrent_attention_mask


@contextlib.contextmanager
def device_reference(ref,device,dtype=None):
    for name in ('embed','final_norm','lm_head','rotary'):
        getattr(ref,name).to(device=device,dtype=dtype)
    original=ref._get_layer_module
    def get(i):return original(i).to(device=device,dtype=dtype)
    ref._get_layer_module=get
    try:yield
    finally:ref._get_layer_module=original


@torch.no_grad()
def fixed_sequence_reference(ref,prefix_ids,continuation,device='cpu',dtype=None):
    return fixed_sequences_reference(ref,{'single':(prefix_ids,continuation)},device,dtype)['single']


@torch.no_grad()
def fixed_sequences_reference(ref,cases,device='cpu',dtype=None):
    """Independent fixed-token cases, each retaining its own native cache."""
    device=torch.device(device)
    with device_reference(ref,device,dtype):
        streams={}
        for name,(prefix_ids,continuation) in cases.items():
            assert prefix_ids.ndim==2 and prefix_ids.shape[0]==1
            prefix_length=prefix_ids.shape[1]
            ids=[prefix_ids.to(device)]+[torch.tensor([[int(t)]],device=device,dtype=torch.long) for t in continuation]
            hidden=[ref.embed(tokens) for tokens in ids]
            positions=[torch.arange(prefix_length,device=device)[None,:]]+[
                torch.tensor([[prefix_length+i]],device=device) for i in range(len(continuation))]
            rotary=[ref.rotary(h,pos) for h,pos in zip(hidden,positions)]
            cache=DynamicCache(config=ref.config)
            full_mask=create_causal_mask(config=ref.config,inputs_embeds=hidden[0],attention_mask=None,
                                         past_key_values=cache,position_ids=positions[0])
            recurrent_mask=create_recurrent_attention_mask(config=ref.config,inputs_embeds=hidden[0],attention_mask=None,
                                                          past_key_values=cache,position_ids=positions[0])
            assert recurrent_mask is None, 'This offline schedule supports only unpadded text'
            streams[name]=(hidden,positions,rotary,cache,full_mask,prefix_length+len(continuation))
        loaded=0
        for i,kind in enumerate(ref.config.layer_types):
            module=ref._get_layer_module(i)
            ref._load_layer_into_module(i,module);loaded+=1
            for hidden,positions,rotary,cache,full_mask,_ in streams.values():
                for j in range(len(hidden)):
                    # For S=1 every stored key is causal; the native additive
                    # mask is zero, so omitting it preserves the result.
                    mask=full_mask if kind=='full_attention' and j==0 else None
                    result=module(hidden[j],position_embeddings=rotary[j],attention_mask=mask,
                                  position_ids=positions[j],past_key_values=cache,use_cache=True)
                    hidden[j]=result[0] if isinstance(result,tuple) else result
            ref._release_layer(module)
            if i%8==0 or i==len(ref.config.layer_types)-1:
                print('REFERENCE_SEQUENCE_LAYER',str(device),i,flush=True)
        outputs={}
        for name,(hidden,_,_,cache,_,expected_length) in streams.items():
            outputs[name]=[ref.lm_head(ref.final_norm(h))[:,-1:,:].clone() for h in hidden]
            assert cache.get_seq_length()==expected_length
        assert loaded==ref.config.num_hidden_layers
    return outputs
