/** 혼합 훈련장의 실제 꼭짓점 높이를 브라우저에서 직교 투영한다.
 * 전체 보기에는 20cm 간격을 사용하고 개별 타일은 5cm 삼각형을 표시한다.
 * Canvas 픽셀 버퍼와 깊이 검사를 사용하며 외부 라이브러리를 불러오지 않는다. */
function projectMap(data, heights, selected, yaw, pitch, scale, width, height) {
  const full = selected < 0, step = full ? 4 : 1, n = full ? 500 : 200;
  const ox = full ? 0 : Math.floor(selected/10)*200, oy = full ? 0 : (selected%10)*200;
  const spacing = step*.05, az = yaw*Math.PI/180, el = pitch*Math.PI/180;
  const ca=Math.cos(az), sa=Math.sin(az), ce=Math.cos(el), se=Math.sin(el);
  const span = n*spacing, size = Math.min(width/(span*1.51),height/(span*1.46*se + (full?2.5:2.4)*scale*ce+.12*span));
  const pixels = new Uint8ClampedArray(width*height*4);
  const zbuf = new Float32Array(width*height).fill(-Infinity);
  const len=(n+1)**2, px=new Float32Array(len), py=new Float32Array(len), pz=new Float32Array(len);
  const Z=new Float32Array(len), obstacle=new Uint8Array(len);
  const colors=data.cells.map(t=>data.colors[t.kind]);
  const stone=[93,86,79], wood=[130,67,29], edge=[65,85,76];
  const center = full ? 0 : data.cells[selected].middle;
  function vertex(i,x,y,z) {
    const deep=x*ca+y*sa;
    px[i]=width*.5+size*(x*sa-y*ca);
    py[i]=height*.48-size*(deep*se+z*ce);
    pz[i]=-ce*deep+se*z;
  }
  for(let y=0;y<=n;y++) for(let x=0;x<=n;x++){
    const id=y*(n+1)+x, sample=heights[(oy+y*step)*2001+ox+x*step];
    obstacle[id]=sample>3000;
    const z=(sample-(obstacle[id]?6000:0))*.001;
    Z[id]=z;
    vertex(id,(x-n/2)*spacing,(y-n/2)*spacing,(z-center)*scale);
  }
  function triangle(a,b,c,rgb,light){
    const ax=px[a], ay=py[a], bx=px[b]-ax, by=py[b]-ay, cx=px[c]-ax, cy=py[c]-ay;
    const det=bx*cy-by*cx;
    if(Math.abs(det)<1e-7)return;
    const xl=Math.max(0,Math.ceil(Math.min(ax,px[b],px[c]))), xr=Math.min(width-1,Math.floor(Math.max(ax,px[b],px[c])));
    const yl=Math.max(0,Math.ceil(Math.min(ay,py[b],py[c]))), yr=Math.min(height-1,Math.floor(Math.max(ay,py[b],py[c])));
    for(let y=yl;y<=yr;y++) for(let x=xl;x<=xr;x++){
      const u=((x-ax)*cy-(y-ay)*cx)/det, v=((y-ay)*bx-(x-ax)*by)/det;
      if(u<-.00001 || v<-.00001 || u+v>1.00001) continue;
      const depth=pz[a]+u*(pz[b]-pz[a])+v*(pz[c]-pz[a]), k=y*width+x;
      if(depth<zbuf[k]) continue;
      zbuf[k]=depth;
      pixels[4*k]=rgb[0]*light; pixels[4*k+1]=rgb[1]*light; pixels[4*k+2]=rgb[2]*light; pixels[4*k+3]=255;
    }
  }
  function shine(dx,dy){
    const x=dx/spacing,y=dy/spacing;
    return .48+.72*Math.max(0,(.74+.61*x-.28*y)/Math.sqrt(1+x*x+y*y));
  }
  for(let y=0;y<n;y++)for(let x=0;x<n;x++){
    const a=y*(n+1)+x,b=a+1,c=a+n+2,d=c-1;
    const idx=full ? 10*Math.floor(x/50)+Math.floor(y/50) : selected;
    let rgb=colors[idx], k=1;
    if(obstacle[a]+obstacle[b]+obstacle[c]+obstacle[d]>=2)rgb=data.cells[idx].objects===3?wood:stone;
    else if(full && (x%50===0||y%50===0)) k=.77;
    else if(!full && (x===20 || y===20 || x===180 || y===180) && (x+y)%6<3)rgb=edge;
    else if(!full && Math.abs(Math.hypot(x-100,y-100)-20)<.68) rgb=[243,249,210];
    triangle(a,b,c,rgb,k*shine(Z[b]-Z[a],Z[c]-Z[b]));
    triangle(a,c,d,rgb,k*shine(Z[c]-Z[d],Z[d]-Z[a]));
  }
  return pixels;
}
