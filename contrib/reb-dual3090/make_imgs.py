from PIL import Image, ImageDraw, ImageFont
import textwrap
P=("The quarterly maintenance window for the Halcyon data center begins on March 14 at 02:00 UTC "
   "and ends at 05:30 UTC. During this period, storage cluster B-7 will be upgraded to firmware 4.12.3, "
   "and 18 compute nodes will be rebooted in two waves. Contact the on-call engineer, Priya Ramanathan, "
   "at extension 4471 if any service remains degraded after 06:00 UTC.")
open("ocr_truth.txt","w").write(P)
f=ImageFont.truetype("C:/Windows/Fonts/segoeui.ttf",26)
lines=textwrap.wrap(P,62)
im=Image.new("RGB",(980,60+38*len(lines)),"white"); d=ImageDraw.Draw(im)
for i,l in enumerate(lines): d.text((30,30+38*i),l,fill="black",font=f)
im.save("ocr.png")
# bar chart
vals={"North":42,"South":67,"East":29,"West":55}
W,H=900,560; im=Image.new("RGB",(W,H),"white"); d=ImageDraw.Draw(im)
ft=ImageFont.truetype("C:/Windows/Fonts/segoeui.ttf",24); fs=ImageFont.truetype("C:/Windows/Fonts/segoeui.ttf",20)
d.text((250,15),"2026 Q3 widget sales by region (units)",fill="black",font=ft)
x0,y0,yb=90,70,480; d.line((x0,yb,W-40,yb),fill="black",width=2); d.line((x0,y0,x0,yb),fill="black",width=2)
for t in range(0,81,20):
    y=yb-(yb-y0)*t/80; d.line((x0-6,y,x0,y),fill="black"); d.text((x0-45,y-12),str(t),fill="black",font=fs)
cols=["#4472c4","#ed7d31","#a5a5a5","#70ad47"]
for i,(k,v) in enumerate(vals.items()):
    bx=x0+50+i*190; top=yb-(yb-y0)*v/80
    d.rectangle((bx,top,bx+110,yb),fill=cols[i]); d.text((bx+30,yb+10),k,fill="black",font=fs); d.text((bx+38,top-28),str(v),fill="black",font=fs)
im.save("chart.png")
print(len(lines),"lines")
