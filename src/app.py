"""
app.py - Interactive web interface (HASSINE Imane)
=============================================
Pure Python standard library (http.server): no Flask/Streamlit needed.
Run:  python run_app.py   then open  http://127.0.0.1:8050
"""
import json, threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs
from .agents import AirQualitySystem

PAGE = r"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>Air Quality Multi-Agent System - Project 12</title>
<style>
:root{--bg:#f5f7fa;--card:#fff;--ink:#1d2733;--mut:#667385;--line:#dfe5ec;--accent:#1f6feb}
*{box-sizing:border-box}body{margin:0;font-family:Segoe UI,Arial,sans-serif;background:var(--bg);color:var(--ink)}
header{background:#14233a;color:#fff;padding:16px 28px}header h1{margin:0;font-size:20px}header p{margin:4px 0 0;color:#aab7c9;font-size:13px}
main{max-width:1150px;margin:18px auto;padding:0 18px;display:grid;grid-template-columns:300px 1fr;gap:18px}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:16px}
label{display:block;font-size:12px;color:var(--mut);margin:12px 0 4px;font-weight:600}
select,input{width:100%;padding:8px;border:1px solid var(--line);border-radius:6px;font-size:14px}
button{margin-top:16px;width:100%;padding:11px;background:var(--accent);color:#fff;border:0;border-radius:6px;font-size:15px;cursor:pointer}
button.sec{background:#e8edf3;color:var(--ink);margin-top:8px}
.kpis{display:grid;grid-template-columns:repeat(3,1fr);gap:12px}.kpi{border:1px solid var(--line);border-radius:8px;padding:12px}
.kpi b{display:block;font-size:26px;margin-top:4px}.kpi span{font-size:12px;color:var(--mut)}
.level{padding:14px;border-radius:8px;margin-top:14px;color:#fff;font-size:15px}
.l0{background:#2e9e5b}.l1{background:#c9a400}.l2{background:#e07b00}.l3{background:#c62828}
.msg{border-left:3px solid var(--accent);padding:6px 10px;margin:8px 0;font-size:13px;background:#f8fafc}.msg i{color:var(--mut);font-style:normal;font-size:11px}
h3{margin:0 0 8px;font-size:14px}small{color:var(--mut)}table{border-collapse:collapse;width:100%;font-size:13px}td,th{padding:5px 8px;border-bottom:1px solid var(--line);text-align:right}th:first-child,td:first-child{text-align:left}
.hint{font-size:11px;color:var(--mut);margin-top:3px}
</style></head><body>
<header><h1>Environmental Surveillance &amp; Air Quality - Multi-Agent System</h1>
<p>LSTM forecast (PM2.5, NO2) &middot; Linear regression (traffic effect) &middot; Logistic regression (health alert) &middot; Coordinator (restriction measures)</p></header>
<main>
<div class="card"><h3>Control panel</h3>
<label>City</label><select id="city"></select>
<label>Decision date (forecast is for the next day)</label><select id="date"></select>
<label style="margin-top:18px">Manual override of today's measurements <small>(optional)</small></label>
<input id="o_pm25" type="number" placeholder="PM2.5 today (AQI points)"><div style="height:6px"></div>
<input id="o_no2" type="number" placeholder="NO2 today"><div style="height:6px"></div>
<input id="o_traffic" type="number" step="0.1" placeholder="Traffic index (1.0 = typical day)">
<div class="hint">Leave empty to use recorded data. Try PM2.5 = 160 to simulate a smoke/smog episode. Traffic index: 1.0 = typical day, 0.6 = strong drop.</div>
<button onclick="run()">Run the agents</button><button class="sec" onclick="clearO()">Clear overrides</button>
<div style="margin-top:20px"><h3>Model quality (test period)</h3><div id="metrics"><small>loading...</small></div></div></div>
<div>
<div class="card"><div class="kpis">
<div class="kpi"><span>Today (observed)</span><b id="k_now">-</b><small id="k_now2"></small></div>
<div class="kpi"><span>LSTM forecast tomorrow PM2.5</span><b id="k_pm">-</b><small id="k_no2"></small></div>
<div class="kpi"><span>Alert probability (PM2.5 &ge; 51)</span><b id="k_p">-</b><small id="k_act"></small></div></div>
<div id="level" class="level l0">Choose a city and a date, then press "Run the agents".</div></div>
<div class="card" style="margin-top:14px"><h3>Last 30 days of PM2.5 and forecast</h3><svg id="chart" width="100%" viewBox="0 0 760 260"></svg>
<small>Blue = observed PM2.5, orange dot = LSTM forecast, green dot = actual next-day value (if known), red dashed line = alert threshold.</small></div>
<div class="card" style="margin-top:14px"><h3>Messages exchanged between the agents</h3><div id="log"><small>-</small></div></div>
</div></main>
<script>
const $=id=>document.getElementById(id);
async function api(u,o){const r=await fetch(u,o);return r.json()}
async function init(){const c=await api('/api/cities');$('city').innerHTML=c.cities.map(x=>`<option>${x}</option>`).join('');
 $('city').onchange=loadDates;await loadDates();const m=await api('/api/metrics');showMetrics(m)}
async function loadDates(){const d=await api('/api/dates?city='+encodeURIComponent($('city').value));
 $('date').innerHTML=d.dates.map(x=>`<option>${x}</option>`).join('');$('date').selectedIndex=Math.max(0,d.dates.indexOf(d.dates.find(x=>x>='2020-09-10')||d.dates[0]))}
function clearO(){['o_pm25','o_no2','o_traffic'].forEach(i=>$(i).value='')}
function showMetrics(m){const t=m.test,a=m.alert_test;
 $('metrics').innerHTML=`<table><tr><th></th><th>LSTM</th><th>Persist.</th></tr>
 <tr><td>PM2.5 MAE</td><td>${t.pm25.mae.toFixed(1)}</td><td>${t.persistence_pm25.mae.toFixed(1)}</td></tr>
 <tr><td>PM2.5 R2</td><td>${t.pm25.r2.toFixed(2)}</td><td>${t.persistence_pm25.r2.toFixed(2)}</td></tr>
 <tr><td>NO2 MAE</td><td>${t.no2.mae.toFixed(1)}</td><td>${t.persistence_no2.mae.toFixed(1)}</td></tr>
 <tr><td>NO2 R2</td><td>${t.no2.r2.toFixed(2)}</td><td>${t.persistence_no2.r2.toFixed(2)}</td></tr></table>
 <table style="margin-top:8px"><tr><td>Alert AUC</td><td>${a.auc.toFixed(3)}</td></tr><tr><td>Alert F1</td><td>${a.f1.toFixed(2)}</td></tr><tr><td>Alert recall</td><td>${a.recall.toFixed(2)}</td></tr><tr><td>Alert precision</td><td>${a.precision.toFixed(2)}</td></tr>
 <tr><td>Traffic effect t-stat (|t|&lt;2 = none)</td><td>${m.traffic.t_stat.toFixed(1)}</td></tr></table>`}
async function run(){
 const body={city:$('city').value,date:$('date').value,overrides:{pm25:$('o_pm25').value,no2:$('o_no2').value,traffic:$('o_traffic').value}};
 const r=await api('/api/run',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
 if(r.error){$('level').className='level l3';$('level').textContent=r.error;return}
 $('k_now').textContent=r.today.pm25.toFixed(0);$('k_now2').textContent=`PM2.5 | NO2 ${r.today.no2.toFixed(1)} | traffic idx ${r.today.traffic.toFixed(2)}`;
 $('k_pm').textContent=r.forecast.pm25.toFixed(0);$('k_no2').textContent='NO2: '+r.forecast.no2.toFixed(1)+(r.actual_next?` | actual PM2.5: ${r.actual_next.pm25.toFixed(0)}`:'');
 $('k_p').textContent=(r.alert.prob*100).toFixed(0)+'%';$('k_act').textContent=r.alert.triggered?'ALERT TRIGGERED':'below alert threshold ('+(r.alert.threshold*100).toFixed(0)+'%)';
 const d=r.decision;$('level').className='level l'+d.level;
 $('level').innerHTML=`<b>${d.label}</b><br>${d.measures}<br><small style="color:#fff">Assumed traffic cut: ${d.traffic_cut_pct.toFixed(0)}% &rarr; expected PM2.5 drop ${d.pm25_expected_drop.toFixed(1)} points &rarr; ${d.pm25_after.toFixed(0)} ${d.sufficient?'(back under the threshold)':'(traffic measures alone are NOT sufficient)'}</small>`;
 $('log').innerHTML=r.messages.map(m=>`<div class="msg"><i>${m.sender} &rarr; ${m.to} [${m.kind}]</i><br>${m.text}</div>`).join('');
 chart(r)}
function chart(r){const h=r.history,W=760,H=260,L=44,R=14,T=14,B=30,n=h.pm25.length+1;
 const vals=h.pm25.concat([r.forecast.pm25,r.threshold,r.actual_next?r.actual_next.pm25:0]);const mx=Math.max(...vals)*1.1;
 const x=i=>L+i*(W-L-R)/(n-1),y=v=>H-B-v*(H-B-T)/mx;let s='';
 for(let k=0;k<=4;k++){const v=mx*k/4;s+=`<line x1="${L}" x2="${W-R}" y1="${y(v)}" y2="${y(v)}" stroke="#e5eaf0"/><text x="${L-6}" y="${y(v)+4}" font-size="10" text-anchor="end" fill="#667385">${v.toFixed(0)}</text>`}
 s+=`<line x1="${L}" x2="${W-R}" y1="${y(r.threshold)}" y2="${y(r.threshold)}" stroke="#c62828" stroke-dasharray="5 4"/><text x="${W-R}" y="${y(r.threshold)-4}" font-size="10" text-anchor="end" fill="#c62828">threshold ${r.threshold}</text>`;
 s+=`<polyline fill="none" stroke="#1f6feb" stroke-width="2" points="${h.pm25.map((v,i)=>x(i)+','+y(v)).join(' ')}"/>`;
 const last=h.pm25.length-1;s+=`<line x1="${x(last)}" y1="${y(h.pm25[last])}" x2="${x(n-1)}" y2="${y(r.forecast.pm25)}" stroke="#e07b00" stroke-dasharray="3 3"/><circle cx="${x(n-1)}" cy="${y(r.forecast.pm25)}" r="6" fill="#e07b00"/>`;
 if(r.actual_next)s+=`<circle cx="${x(n-1)}" cy="${y(r.actual_next.pm25)}" r="5" fill="#2e9e5b"/>`;
 [0,Math.floor(last/2),last].forEach(i=>s+=`<text x="${x(i)}" y="${H-10}" font-size="10" text-anchor="middle" fill="#667385">${h.dates[i]}</text>`);
 s+=`<text x="${x(n-1)}" y="${H-10}" font-size="10" text-anchor="middle" fill="#667385">next day</text>`;$('chart').innerHTML=s}
init();
</script></body></html>"""


def make_handler(system):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a): pass
        def _send(self, obj, code=200, ctype="application/json"):
            body = obj.encode() if isinstance(obj, str) else json.dumps(obj, default=float).encode()
            self.send_response(code); self.send_header("Content-Type", ctype + "; charset=utf-8")
            self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
        def do_GET(self):
            u = urlparse(self.path); q = parse_qs(u.query)
            if u.path == "/": return self._send(PAGE, ctype="text/html")
            if u.path == "/api/cities": return self._send({"cities": system.data.cities})
            if u.path == "/api/dates": return self._send({"dates": system.available_dates(q.get("city", [system.data.cities[0]])[0])})
            if u.path == "/api/metrics": return self._send({k: v for k, v in system.metrics.items() if k != "lstm_history"})
            self._send({"error": "not found"}, 404)
        def do_POST(self):
            if self.path != "/api/run": return self._send({"error": "not found"}, 404)
            try:
                req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                self._send(system.run(req["city"], req["date"], req.get("overrides")))
            except Exception as e:
                self._send({"error": f"Could not run the agents: {e}"}, 400)
    return H


def serve(port=8050, system=None, block=True):
    system = system or AirQualitySystem(verbose=False)
    srv = ThreadingHTTPServer(("127.0.0.1", port), make_handler(system))
    print(f"Interface running at http://127.0.0.1:{port}  (Ctrl+C / interrupt the kernel to stop)")
    if block: srv.serve_forever()
    else: threading.Thread(target=srv.serve_forever, daemon=True).start(); return srv
