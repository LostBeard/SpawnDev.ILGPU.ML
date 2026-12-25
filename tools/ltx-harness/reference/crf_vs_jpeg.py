"""crf_vs_jpeg.py : which JPEG quality takes from a picture what the reference's preparation (blur 3x3 sigma 1, then one H.264 frame at CRF 29, preset veryfast) takes. Photos and drawings at 704 x 480.
Needs ffmpeg, Pillow and numpy. LtxCondition.Compression's default comes from here."""
import subprocess,io,os,numpy as np
from PIL import Image,ImageDraw
R=os.path.join(os.path.dirname(os.path.abspath(__file__)),'../../../SpawnDev.ILGPU.ML.Demo/wwwroot/samples/'); W,H=704,480
def cover(im):
    w,h=im.size; k=max(W/w,H/h); im=im.resize((round(w*k),round(h*k)),Image.BICUBIC); x,y=(im.size[0]-W)//2,(im.size[1]-H)//2; return im.crop((x,y,x+W,y+H))
def ball():
    im=Image.new('RGB',(W*2,H*2),(150,205,240)); d=ImageDraw.Draw(im); d.rectangle((0,H*1.35,W*2,H*2),fill=(110,180,90)); d.ellipse((560,420,860,720),fill=(215,60,50),outline=(30,20,20),width=8); d.ellipse((620,470,700,540),fill=(250,190,180)); return im.resize((W,H),Image.LANCZOS)
def house():
    im=Image.new('RGB',(W*2,H*2),(245,240,225)); d=ImageDraw.Draw(im); d.rectangle((400,400,1000,860),fill=(235,205,120),outline=(20,20,20),width=6); d.polygon([(350,400),(1050,400),(700,150)],fill=(170,70,60),outline=(20,20,20)); d.rectangle((640,600,760,860),fill=(90,60,40),outline=(20,20,20),width=6)
    for x in (460,840): d.rectangle((x,500,x+100,600),fill=(170,215,240),outline=(20,20,20),width=6)
    return im.resize((W,H),Image.LANCZOS)
k=np.exp(-np.array([-1,0,1])**2/2.0); k/=k.sum()
def blur(a):
    for ax in (0,1):
        p=np.pad(a,[(1,1) if i==ax else (0,0) for i in range(3)],mode='reflect'); s=lambda o: np.take(p,range(o,o+a.shape[ax]),axis=ax); a=k[0]*s(0)+k[1]*s(1)+k[2]*s(2)
    return a
def h264(a,crf=29):
    enc=subprocess.run(['ffmpeg','-v','error','-f','rawvideo','-pix_fmt','rgb24','-s',f'{W}x{H}','-r','1','-i','-','-frames:v','1','-c:v','libx264','-crf',str(crf),'-preset','veryfast','-threads','1','-pix_fmt','yuv420p','-f','h264','-'],input=a.tobytes(),capture_output=True,check=True).stdout
    dec=subprocess.run(['ffmpeg','-v','error','-f','h264','-i','-','-pix_fmt','rgb24','-f','rawvideo','-'],input=enc,capture_output=True,check=True).stdout
    return np.frombuffer(dec[:W*H*3],np.uint8).reshape(H,W,3).astype(np.float64),len(enc)
def jpeg(a,q):
    b=io.BytesIO(); Image.fromarray(a).save(b,'JPEG',quality=q); n=b.tell(); return np.asarray(Image.open(b).convert('RGB')).astype(np.float64),n
rms=lambda x: float(np.sqrt((x**2).mean())); edge=lambda x: float(np.abs(np.diff(x,axis=0)).mean()+np.abs(np.diff(x,axis=1)).mean())
qs=[10,15,20,25,30,35,40,45,50,55,60,65,70,75,80,85,90]; best=[]
for name,im in [('cat',cover(Image.open(R+'cat.jpg').convert('RGB'))),('house photo',cover(Image.open(R+'house.jpg').convert('RGB'))),('landscape',cover(Image.open(R+'landscape.jpg').convert('RGB'))),('street',cover(Image.open(R+'street.jpg').convert('RGB'))),('drawn ball',ball()),('drawn house',house())]:
    a=np.asarray(im).astype(np.float64); b=blur(a); b8=b.clip(0,255).astype(np.uint8); v,n=h264(b8); e=rms(v-b8); js=[(q,)+jpeg(b8,q) for q in qs]; er=[rms(j-b8) for _,j,_ in js]
    q=min(range(len(qs)),key=lambda i:abs(np.log(er[i]/e))); q2=min(range(len(qs)),key=lambda i: rms(js[i][1]-v)); best.append(qs[q])
    print(f'{name:12} blur alone takes {rms(b-a):5.2f}; CRF 29 takes {e:5.2f} ({n:6} bytes, edges {edge(v)/edge(b):.3f}); same loss: quality {qs[q]} ({er[q]:.2f}, {js[q][2]} bytes, edges {edge(js[q][1])/edge(b):.3f}); quality 35: {er[qs.index(35)]:.2f}, 50: {er[qs.index(50)]:.2f}, 75: {er[qs.index(75)]:.2f}')
print('best qualities',best)
