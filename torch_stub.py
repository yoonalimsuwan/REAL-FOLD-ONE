import sys, types, importlib.abc, importlib.machinery
class _D:
    def __init__(self,*a,**k): pass
    def __call__(self,*a,**k):
        if len(a)==1 and callable(a[0]) and not k: return a[0]
        return _D()
    def __getattr__(self,n):
        if n.startswith('__'): raise AttributeError(n)
        return _D()
    def __iter__(self): return iter(())
class _Mod(types.ModuleType):
    def __getattr__(self,n):
        if n.startswith('__'): raise AttributeError(n)
        return _D()
class _Finder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def find_spec(self,name,path,target=None):
        if name=='torch' or name.startswith('torch.'): return importlib.machinery.ModuleSpec(name,self,is_package=True)
    def create_module(self,spec): return _Mod(spec.name)
    def exec_module(self,mod):
        mod.__path__=[]
        if mod.__name__=='torch.nn':
            class Module:
                def __init__(self,*a,**k): pass
            class Parameter(_D): pass
            mod.Module=Module; mod.Parameter=_D()
            class _L(Module): pass
            for n in ('Linear','Sequential','ModuleList','ModuleDict','Embedding','LayerNorm','Dropout','MultiheadAttention','Conv1d','Conv2d','Conv3d','GELU','ReLU','SiLU','Tanh','Identity','Softplus','TransformerEncoderLayer','TransformerEncoder'): setattr(mod,n,type(n,(Module,),{}))
        if mod.__name__=='torch.autograd':
            class Function:
                pass
            mod.Function=Function
        if mod.__name__=='torch.utils.data':
            mod.Dataset=type('Dataset',(),{}); mod.DataLoader=_D()
class Tensor: pass
class device:
    def __init__(self,*a,**k): pass
class dtype: pass
class Size(tuple): pass
class Generator:
    def __init__(self,*a,**k): pass
class _NoGrad:
    def __call__(self,f=None,*a,**k): return f if callable(f) else self
    def __enter__(self): return self
    def __exit__(self,*a): return False
_orig=_Finder.exec_module
def _exec(self,mod):
    _orig(self,mod)
    if mod.__name__=='torch':
        mod.Tensor=Tensor; mod.device=device; mod.dtype=dtype; mod.Size=Size; mod.Generator=Generator; mod.no_grad=_NoGrad(); mod.inference_mode=_NoGrad(); mod.enable_grad=_NoGrad()
        for n in ('float32','float64','float16','bfloat16','int64','int32','bool','complex64','complex128','long','float'): setattr(mod,n,dtype())
_Finder.exec_module=_exec
sys.meta_path.insert(0,_Finder())
