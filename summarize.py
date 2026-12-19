#!/usr/bin/env python3
"""Summarize the three rerun grids and check moving windows on all N=241 slices."""
from pathlib import Path
import json
import numpy as np
from scipy.interpolate import RectBivariateSpline
from scipy.optimize import brentq

ROOT=Path(__file__).resolve().parent
C=1.006
Y=0.7

def check_windows(path):
    with np.load(path) as d:
        x=d['x']; y=d['y']; ell=d['ell']; g=d['metric']; k=d['k']
    s=RectBivariateSpline(x,y,ell)
    et=k[...,2,2]/ell
    td=2*k[..., :,2]/ell[...,None]-g[..., :,2]*et[...,None]/ell[...,None]**2
    fields={name:RectBivariateSpline(x,y,arr) for name,arr in {
        'ellt':et, 'gxx':g[...,0,0], 'Ftx':td[...,0], 'Fty':td[...,1],
        'theta_x':g[...,0,2]/ell,'theta_y':g[...,1,2]/ell}.items()}
    windows={}
    for name in 'ABCD':
        yy=Y if name in 'AB' else -Y
        lo,hi=(-1.2,-0.008) if name in 'AC' else (0.008,1.2)
        xx=brentq(lambda xx:float(s.ev(xx,yy))-C,lo,hi,xtol=1e-11)
        gx=float(s.ev(xx,yy,dx=1)); ellt=float(fields['ellt'].ev(xx,yy))
        vx=-ellt/gx
        speed2=float(fields['gxx'].ev(xx,yy))*vx**2
        ftx=float(fields['Ftx'].ev(xx,yy)); fty=float(fields['Fty'].ev(xx,yy))
        q=float(fields['theta_y'].ev(xx,yy,dx=1)-fields['theta_x'].ev(xx,yy,dy=1))
        res=np.array([-vx*ftx,ftx,fty+vx*q,ellt+vx*gx])
        windows[name]={'x':xx,'y':yy,'v_x':vx,'speed_squared':speed2,
                       'u_norm':-1+speed2,'iuF_max_abs':float(np.max(np.abs(res)))}
    return {'time':float(path.stem.split('_')[1]),'windows':windows}

summary={'initial_sigma_model':'-phi**2/2+w',
 'elliptic_coefficient':'(eps**2/4)*exp(2*phi+phi**2)*[d_x(x*chi)]**2',
 'parameters':{'kappa':1.0,'H':0.16,'epsilon':0.10,'a0':0.8,'R':1.5,'T':0.09,'dt':0.003,'c':C,'window_y_abs':Y},
 'grids':[]}
for n in (81,161,241):
    d=json.loads((ROOT/f'numerics/N{n}/diagnostics.json').read_text())
    figdir=ROOT/('output' if n==241 else f'output_N{n}')
    f=json.loads((figdir/'figure_diagnostics.json').read_text())
    summary['grids'].append({'N':n,'dx':d['dx'],'w_max':d['w_max'],
      'Hamiltonian_RMS_r09_t009':d['ham_rms_r09_+0.090'],
      'ell_s_t009':d['ell_center_+0.090'],
      'ell_s_t0036':d['ell_center_+0.036'],'ell_s_t0039':d['ell_center_+0.039'],
      'connection_pairs':[fr['pair'] for fr in f['frame_data']],
      'window_speed_squared_max_four_frames':max(w['speed_squared'] for fr in f['frame_data'] for w in fr['window_diagnostics'].values()),
      'iuF_max_abs_four_frames':max(w['iuF_max_abs'] for fr in f['frame_data'] for w in fr['window_diagnostics'].values())})

fd=json.loads((ROOT/'output/figure_diagnostics.json').read_text())
summary['four_frames_window_offsets']=[]
for f in fd['frame_data']:
    offsets={pair:float(z-f['markers_z'][pair[-1]]) for pair,z in f['end_z'].items()}
    summary['four_frames_window_offsets'].append({'time':f['time'],'end_minus_target_reference_z':offsets,'max_abs':max(abs(v) for v in offsets.values())})
lo,hi=fd['frame_data'][1:3]
summary['crossing_time_linear_interpolation']=lo['time']+(C-lo['ell_s'])/(hi['ell_s']-lo['ell_s'])*(hi['time']-lo['time'])
slice_paths=sorted((ROOT/'numerics/N241').glob('slice_*.npz'))
if len(slice_paths) != 31:
    raise RuntimeError('Run numerics/evolve_t0.py 241 first: the full diagnostic summary requires all 31 saved times.')
checks=[check_windows(p) for p in slice_paths]
summary['N241_all_saved_window_checks']={
    'sample_count':len(checks),'t_min':min(r['time'] for r in checks),'t_max':max(r['time'] for r in checks),
    'max_speed_squared':max(w['speed_squared'] for r in checks for w in r['windows'].values()),
    'max_u_norm':max(w['u_norm'] for r in checks for w in r['windows'].values()),
    'max_iuF_abs':max(w['iuF_max_abs'] for r in checks for w in r['windows'].values()),
    'records':checks}
(ROOT/'summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False))
print(json.dumps({key:value for key,value in summary.items() if key!='N241_all_saved_window_checks'},indent=2,ensure_ascii=False))
print('Saved-slice window check:',{k:v for k,v in summary['N241_all_saved_window_checks'].items() if k!='records'})
