"""Pushes the big files below a folder out of Windows' file cache: opening a file unbuffered drops its cached pages when nobody else has it open."""
import ctypes,sys,os
k=ctypes.windll.kernel32; k.CreateFileW.restype=ctypes.c_void_p; n=0
for d,_,fs in os.walk(sys.argv[1]):
    for f in fs:
        p=os.path.join(d,f)
        if os.path.getsize(p)>5e8:
            h=k.CreateFileW(p,0x80000000,7,None,3,0x20000000,None); assert h!=ctypes.c_void_p(-1).value,p; k.CloseHandle(ctypes.c_void_p(h)); n+=1
print(n,'file(s) out of the cache')
