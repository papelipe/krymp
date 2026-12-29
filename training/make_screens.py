"""Three more drawn test images (our own drawing), unlike uigraphic: other fonts, colours, sub-pixel glyph positions."""
import math, random, os
from PIL import Image, ImageDraw, ImageFont
W=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))+'/bench/work/'; O=W+'screens/'; os.makedirs(O,exist_ok=True); T='/usr/share/fonts/truetype/'; I='/usr/share/fonts/opentype/inter/'
F=lambda p,s:ImageFont.truetype(p,s)
def sub(im,xy,t,font,size,fill):
    """text with sub-pixel glyph positions: drawn 4x larger, then box filtered as coverage"""
    f=F(font,size*4); w=int(f.getlength(t))//4+4; h=int(size*1.5); m=Image.new('L',(w*4,h*4),0)
    ImageDraw.Draw(m).text((2,0),t,font=f,fill=255); im.paste(fill,xy,m.resize((w,h),Image.BOX)); return w
random.seed(5)
# 1 dark code editor, monospace, whole-pixel positions, syntax colours
im=Image.new('RGB',(960,640),(30,31,41)); d=ImageDraw.Draw(im); mono=T+'jetbrains-mono/JetBrainsMono-Regular.ttf'
if not os.path.exists(mono): mono=T+'dejavu/DejaVuSansMono.ttf'
d.rectangle((0,0,200,640),fill=(24,25,33)); d.rectangle((200,0,960,32),fill=(20,21,28)); d.rectangle((200,0,340,32),fill=(30,31,41)); d.line((200,1,340,1),fill=(189,147,249),width=2)
for i,n in enumerate(['src','  main.rs','  parser.rs','  lexer.rs','  tree.rs','tests','  parse_ok.rs','  errors.rs','Cargo.toml','README.md','.gitignore']): d.text((16,44+i*24),n,font=F(I+'Inter-Regular.otf',13),fill=(200,202,214) if i!=2 else (255,255,255))
d.text((222,8),'parser.rs',font=F(I+'Inter-Regular.otf',13),fill=(240,240,245))
src='''use std::collections::HashMap;
use crate::lexer::{Token, TokenKind};

/// Turns tokens into a syntax tree.
pub struct Parser<'a> {
    tokens: &'a [Token],
    pos: usize,
    names: HashMap<String, usize>,
}

impl<'a> Parser<'a> {
    pub fn new(tokens: &'a [Token]) -> Self {
        Parser { tokens, pos: 0, names: HashMap::new() }
    }

    fn expect(&mut self, kind: TokenKind) -> Result<&Token, Error> {
        let t = self.tokens.get(self.pos).ok_or(Error::Eof)?;
        if t.kind != kind {
            return Err(Error::Unexpected(t.line, 42));
        }
        self.pos += 1;
        Ok(t)
    }

    // precedence climbing, lowest first
    pub fn expr(&mut self, min: u8) -> Result<Node, Error> {
        let mut left = self.atom()?;
        while let Some(op) = self.peek_op(min) {'''.split('\n')
kw={'use','pub','struct','impl','fn','let','mut','if','return','while','Some','self','Self'}; mf=F(mono,14); cw=mf.getlength('M')
import re
for r,line in enumerate(src):
    y=42+r*21; d.text((212,y),f'{r+1:3d}',font=mf,fill=(98,102,130))
    if r==17: d.rectangle((250,y-1,960,y+19),fill=(44,46,60))
    com=line.strip().startswith('//')
    for m in re.finditer(r'\w+|\S',line):
        w=m.group(); c=(98,114,164) if com else (255,121,198) if w in kw else (139,233,253) if w[0].isupper() else (189,147,249) if w[0].isdigit() else (248,248,242)
        d.text((258+m.start()*cw,y),w,font=mf,fill=c)
im.save(O+'code.ppm')
# 2 web article: serif text and light sans at sub-pixel positions, logo, photo from the dev set
im=Image.new('RGB',(896,704),(255,253,248)); d=ImageDraw.Draw(im); S=T+'liberation/LiberationSerif-Regular.ttf'; D=T+'dejavu/DejaVuSerif-Bold.ttf'
d.ellipse((30,16,70,56),fill=(196,48,43)); d.polygon([(50,22),(64,48),(36,48)],fill=(255,253,248)); sub(im,(80,18),'Fjordposten',D,24,(30,30,30))
for i,t in enumerate(['News','Culture','Sport','Opinion','Weather']): sub(im,(470+i*82,26),t,I+'Inter-Regular.otf',14,(90,84,80))
d.line((30,68,866,68),fill=(30,30,30)); sub(im,(30,82),'Why the old ferry still leaves on time',D,30,(20,20,20)); sub(im,(30,126),'By Ingrid Moe, 14 March. Photographs from the archive.',I+'Inter-Regular.otf',13,(130,120,112))
ph=Image.open(W+'dev/kodim22.ppm').crop((180,120,520,400)); im.paste(ph,(526,160)); sub(im,(526,446),'The harbour as it looked in 1974.',I+'Inter-Regular.otf',12,(130,120,112))
W='the ferry crosses twice a day and nobody on the island remembers a morning when it did not leave while engine room crew says that care matters more than age because every bolt has been replaced at least once and yet harbour master keeps an old logbook with rain wind and passengers written in blue ink so visitors ask for stories instead of tickets'.split()
def para(x,y,w,n):
    f=F(S,17*4); line=''; cap=True
    while n:
        t=random.choice(W); t=t.capitalize() if cap else t; cap=random.random()<.09; t+='.' if cap else ''
        if f.getlength(line+' '+t)/4>w: sub(im,(x,y),line,S,17,(45,42,40)); y+=25; n-=1; line=t
        else: line=(line+' '+t).strip()
    return y
para(30,160,480,11); para(30,452,480,9); para(526,482,340,4); d.rectangle((526,600,866,680),fill=(240,232,214)); sub(im,(542,612),'Subscribe for 49 kr',D,18,(196,48,43)); sub(im,(542,644),'Cancel at any time. No small print.',I+'Inter-Regular.otf',13,(90,84,80))
im.save(O+'article.ppm')
# 3 slide: gradient background, large type, antialiased line chart, pie and logo
w,h=960,576; k=4; im=Image.new('RGB',(w,h)); px=im.load()
for y in range(h):
    for x in range(w): t=(x/w+y/h)/2; px[x,y]=(int(14+30*t),int(60+70*t),int(78+60*t))
big=im.resize((w*k,h*k),Image.BICUBIC); d=ImageDraw.Draw(big); s=lambda *a:tuple(int(v*k) for v in a)
d.rounded_rectangle(s(40,130,560,520),16*k,fill=(250,250,247)); 
for i in range(6): d.line(s(80,170+i*58,540,170+i*58),fill=(222,222,216),width=k)
for c,ph,a in [((232,93,57),0,60),((38,140,132),1.3,45),((70,72,140),2.4,80)]:
    p=[(int((80+j*4.6)*k),int((330-a*math.sin(ph+j/14)-j*.7)*k)) for j in range(100)]; d.line(p,fill=c,width=3*k,joint='curve'); d.ellipse((p[-1][0]-5*k,p[-1][1]-5*k,p[-1][0]+5*k,p[-1][1]+5*k),fill=c)
a0=-90
for f,c in [(.42,(232,93,57)),(.31,(244,190,84)),(.17,(38,140,132)),(.10,(250,250,247))]: d.pieslice(s(620,190,860,430),a0,a0+360*f,fill=c); a0+=360*f
for j in range(3): d.regular_polygon((int((890-j*0)*k),int(60*k),(34-j*11)*k),6,rotation=30*j,fill=[(250,250,247),(232,93,57),(250,250,247)][j])
im=big.resize((w,h),Image.LANCZOS); B=I+'Inter-Bold.otf'
sub(im,(40,32),'Energy use fell 18 % in one year',B,34,(255,255,255)); sub(im,(40,82),'Measured at three sites, January to December',I+'Inter-Regular.otf',18,(196,222,224))
for i in range(6): sub(im,(52,162+i*58),str(250-i*50),I+'Inter-Regular.otf',12,(110,110,106))
for i,m in enumerate(['Jan','Mar','May','Jul','Sep','Nov']): sub(im,(90+i*80,482),m,I+'Inter-Regular.otf',13,(110,110,106))
for i,(t,c) in enumerate([('Heating 42 %',(232,93,57)),('Cooling 31 %',(244,190,84)),('Lighting 17 %',(38,140,132)),('Other 10 %',(250,250,247))]): ImageDraw.Draw(im).rectangle((620+(i%2)*140,456+(i//2)*30,632+(i%2)*140,468+(i//2)*30),fill=c); sub(im,(640+(i%2)*140,452+(i//2)*30),t,I+'Inter-Regular.otf',14,(255,255,255))
im.save(O+'slide.ppm')
