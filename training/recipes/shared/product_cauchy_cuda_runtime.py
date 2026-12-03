"""Small NVRTC/driver bridge using the CUDA runtime already shipped with torch.

No compiler installation, external package, or change to archived training code.
Compiled PTX is cached onD. Kernels run on torch's current CUDA stream.
"""
import ctypes as ct
import hashlib,json,os,time
from pathlib import Path
import torch

CACHE=Path('D:/planD/results/glutamate_product_fusion_20261031/kernels')
_MODULES={}


class Module:
    def __init__(self,source_path,dtype):
        lib=Path(torch.__file__).parent/'lib';self.dll_directory=os.add_dll_directory(str(lib))
        self.nvrtc=ct.WinDLL(str(lib/'nvrtc64_112_0.dll'));self.driver=ct.WinDLL('nvcuda.dll')
        n,d=self.nvrtc,self.driver
        n.nvrtcCreateProgram.argtypes=[ct.POINTER(ct.c_void_p),ct.c_char_p,ct.c_char_p,ct.c_int,ct.c_void_p,ct.c_void_p]
        n.nvrtcCompileProgram.argtypes=[ct.c_void_p,ct.c_int,ct.POINTER(ct.c_char_p)]
        for name in ['nvrtcGetPTXSize','nvrtcGetProgramLogSize']:getattr(n,name).argtypes=[ct.c_void_p,ct.POINTER(ct.c_size_t)]
        for name in ['nvrtcGetPTX','nvrtcGetProgramLog']:getattr(n,name).argtypes=[ct.c_void_p,ct.c_void_p]
        n.nvrtcDestroyProgram.argtypes=[ct.POINTER(ct.c_void_p)];n.nvrtcGetErrorString.restype=ct.c_char_p
        d.cuInit.argtypes=[ct.c_uint];d.cuModuleLoadDataEx.argtypes=[ct.POINTER(ct.c_void_p),ct.c_void_p,ct.c_uint,ct.c_void_p,ct.c_void_p]
        d.cuModuleGetFunction.argtypes=[ct.POINTER(ct.c_void_p),ct.c_void_p,ct.c_char_p]
        d.cuLaunchKernel.argtypes=[ct.c_void_p,*([ct.c_uint]*7),ct.c_void_p,ct.POINTER(ct.c_void_p),ct.c_void_p]
        d.cuGetErrorName.argtypes=[ct.c_int,ct.POINTER(ct.c_char_p)]
        self.check(d.cuInit(0))
        scalar='double' if dtype==torch.float64 else 'float';source=Path(source_path).read_text(encoding='utf-8').replace('typedef SCALAR real;',f'typedef {scalar} real;')
        major,minor=torch.cuda.get_device_capability();opts=[f'--gpu-architecture=compute_{major}{minor}','--std=c++14','--fmad=false','--prec-div=true','--ftz=false']
        digest=hashlib.sha256((source+json.dumps(opts)).encode()).hexdigest();CACHE.mkdir(parents=True,exist_ok=True);ptx_file=CACHE/(digest+'.ptx');tic=time.perf_counter()
        self.compiled_now=not ptx_file.exists()
        if not ptx_file.exists():
            program=ct.c_void_p();err=n.nvrtcCreateProgram(ct.byref(program),source.encode(),b'product.cu',0,None,None)
            if err:raise RuntimeError(n.nvrtcGetErrorString(err))
            options=(ct.c_char_p*len(opts))(*[o.encode() for o in opts]);err=n.nvrtcCompileProgram(program,len(opts),options)
            log_size=ct.c_size_t();n.nvrtcGetProgramLogSize(program,ct.byref(log_size));log=ct.create_string_buffer(log_size.value);n.nvrtcGetProgramLog(program,log)
            (CACHE/(digest+'.log')).write_bytes(log.value)
            if err:raise RuntimeError('NVRTC: '+log.value.decode(errors='replace'))
            size=ct.c_size_t();n.nvrtcGetPTXSize(program,ct.byref(size));buf=ct.create_string_buffer(size.value);n.nvrtcGetPTX(program,buf);ptx_file.write_bytes(buf.raw);n.nvrtcDestroyProgram(ct.byref(program))
        ptx=ct.create_string_buffer(ptx_file.read_bytes());self.module=ct.c_void_p();self.check(d.cuModuleLoadDataEx(ct.byref(self.module),ptx,0,None,None))
        self.functions={};self.dtype=dtype;self.build_s=time.perf_counter()-tic;self.ptx=str(ptx_file)

    def check(self,result):
        if result:
            name=ct.c_char_p();self.driver.cuGetErrorName(result,ct.byref(name));raise RuntimeError(f'CUDA driver{result}: {name.value}')

    def launch(self,name,grid,block,args):
        if name not in self.functions:
            fn=ct.c_void_p();self.check(self.driver.cuModuleGetFunction(ct.byref(fn),self.module,name.encode()));self.functions[name]=fn
        values=[]
        for value in args:
            if isinstance(value,torch.Tensor):values.append(ct.c_void_p(value.data_ptr()))
            elif isinstance(value,int):values.append(ct.c_int(value))
            elif isinstance(value,float):values.append((ct.c_double if self.dtype==torch.float64 else ct.c_float)(value))
            else:raise TypeError(type(value))
        pointers=(ct.c_void_p*len(values))(*[ct.cast(ct.pointer(v),ct.c_void_p).value for v in values])
        stream=ct.c_void_p(torch.cuda.current_stream().cuda_stream)
        self.check(self.driver.cuLaunchKernel(self.functions[name],*grid,*block,0,stream,pointers,None))


def get_module(dtype):
    if dtype not in _MODULES:_MODULES[dtype]=Module(Path(__file__).with_name('product_cauchy_fused.cu'),dtype)
    return _MODULES[dtype]
