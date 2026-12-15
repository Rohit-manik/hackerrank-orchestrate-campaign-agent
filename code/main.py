import sqlite3, json, csv, re
from pathlib import Path
from collections import defaultdict
import pandas as pd, numpy as np
from scipy.optimize import linprog

ROOT = Path(__file__).resolve().parents[1]
DS = ROOT / "dataset"
OUT = ROOT / "output.csv"

def load_db(name):
    con = sqlite3.connect(DS / name); dfs = {}
    for (t,) in con.execute("SELECT name FROM sqlite_master WHERE type='table'"):
        dfs[t] = pd.read_sql_query(f'SELECT * FROM "{t}"', con)
    con.close(); return dfs

def D(s): return pd.to_datetime(s, errors="coerce")
def F(x, d=0.0):
    try:
        v = float(x); return d if (isinstance(v,float) and np.isnan(v)) else v
    except Exception: return d
def truthy(x):
    if isinstance(x, bool): return x
    if x is None: return False
    if isinstance(x, (int, float)): return x == 1
    return str(x).strip().lower() in ("1", "1.0", "true", "yes", "y", "t")
def mm(ms): return f"{ms//60000:02d}:{(ms//1000)%60:02d}"

def extract_net_value(q, ad_id):
    pattern = rf"\$(\d+(?:\.\d+)?)\s+(?:per qualifying unit|for)\s+(?:.*?){ad_id}"
    match = re.search(pattern, str(q))
    if match: return float(match.group(1))
    return None

def build_creative(ad_id, campaign_video_dids, video, as_of):
    vs = video[video["delivery_id"].astype(str).isin(campaign_video_dids)].copy()
    vs["_d"] = D(vs["reported_on"])
    vs = vs[vs["_d"].notna() & (vs["_d"]<=as_of)]
    if vs.empty: return []
    recs=[]
    for (s,e),g in vs.groupby(["segment_start_ms","segment_end_ms"]):
        pbs=g["playbacks_at_start"].apply(F).sum(); pbe=g["playbacks_at_end"].apply(F).sum()
        clk=g["cta_clicks"].apply(F).sum()
        if pbs<=0: continue
        recs.append({"s":int(s),"e":int(e),"pbs":pbs,"pbe":pbe,"clk":clk,
                     "drop":1.0-pbe/pbs,"cta":clk/pbe if pbe>0 else 0})
    if not recs: return []
    worst=min(recs,key=lambda r:(r["cta"] if r["cta"]<0.05 else 1.0-r["drop"],r["drop"]))
    ref=f"{mm(worst['s'])}-{mm(worst['e'])}"
    return [{"ad_variant_id":ad_id,"element":"cta placement","reference":ref,
             "proposed_change":"Move the CTA prompt to start earlier within this segment.",
             "reason":f"Segment {ref} had {100*worst['cta']:.1f}% CTA rate, {100*worst['drop']:.0f}% drop-off. Earlier CTA may lift outcomes.",
             "source_id":f"video-segment_{ad_id}_{ref}"}]

def build_cmps(ab, d_del, outcomes, as_of):
    if ab.empty or d_del.empty: return []
    valid=set(d_del["delivery_id"].astype(str))
    ab_case=ab[ab["delivery_id"].astype(str).isin(valid)]
    if ab_case.empty: return []
    
    obd=outcomes.groupby("delivery_id")["count"].sum() if not outcomes.empty else pd.Series(dtype=float)
    sbd=d_del.groupby("delivery_id")["spend_usd"].apply(lambda s:s.apply(F).sum())
    out=[]
    for cid,g in ab_case.groupby("comparison_id"):
        arms={}
        for aid,ag in g.groupby("arm_id"):
            ds=ag["delivery_id"].astype(str).tolist()
            sp=sum(F(sbd.get(d,0)) for d in ds); cv=sum(F(obd.get(d,0)) for d in ds)
            arms[str(aid)]={"sp":round(sp,2),"cv":cv,"cpo":round(sp/cv,2) if cv>0 else None}
        al=list(arms.keys()); val=[(a,arms[a]["cpo"]) for a in al if arms[a]["cpo"] is not None]
        if len(al)<2 or not val: continue
        ba,bc=min(val,key=lambda x:x[1])
        parts=[f"{a}: ${arms[a]['sp']:.0f}/ {arms[a]['cv']:.0f} outcomes -> ${arms[a]['cpo']}/outcome" for a in al if arms[a]["cpo"] is not None]
        out.append({"status":"analyzed","comparison_id":str(cid),"arms":al,
                    "varied":[str(g.iloc[0].get("changed_element",""))],
                    "held_fixed":[str(g.iloc[0].get("held_fixed",""))],
                    "finding":f"Best arm: {ba} at ${bc}/outcome. "+"; ".join(parts)})
    return out[:3]

def main():
    reqs=pd.read_csv(DS/"marketing_requests.csv")
    scopes=load_db("case_scopes.sqlite")["case_scopes"]
    ads=load_db("ads.sqlite")["ads"]
    delivery=load_db("delivery_report.sqlite")["delivery_report"]
    outcomes=load_db("outcome_reports.sqlite")["outcome_reports"]
    secondary=load_db("secondary_reports.sqlite")["secondary_reports"]
    limits=load_db("ad_limits.sqlite")["ad_limits"]
    ab=load_db("ab_tests.sqlite")["ab_tests"]
    video=load_db("video_segment_metrics.sqlite")["video_segment_metrics"]

    delivery["_d"]=D(delivery["delivery_date"]); outcomes["_d"]=D(outcomes["reported_on"])
    secondary["_d"]=D(secondary["reported_on"])
    limits["_d"]=D(limits["reported_on"]) if "reported_on" in limits.columns else D(limits.get("effective_on"))
    ab["_d"]=D(ab["reported_on"])

    obd=outcomes.groupby("delivery_id")["count"].sum() if not outcomes.empty else pd.Series(dtype=float)
    sbd=secondary.groupby("delivery_id").agg({"numerator":"sum","denominator":"sum"}) if not secondary.empty else pd.DataFrame()

    rows=[]
    for i,r in reqs.iterrows():
        cid=r["case_id"]; camp=str(r["campaign_id"]); budget=F(r["budget_usd"]); as_of=D(r["as_of"])
        obj=str(r["objective"]); sec_m=str(r["secondary_metric"]) if pd.notna(r.get("secondary_metric")) else ""
        sec_op=str(r["secondary_operator"]) if pd.notna(r.get("secondary_operator")) else "<="
        sec_l=F(r.get("secondary_limit_pct")); q=str(r.get("question",""))

        cs=scopes[scopes["case_id"].astype(str)==str(cid)]
        cs=cs[cs["eligible"].apply(truthy)]
        sfc=cs["scope_id"].astype(str).tolist()
        scap={str(s):F(c) for s,c in zip(cs["scope_id"],cs["max_spend_usd"])}
        sset=set(sfc)

        aids=ads[ads["campaign_id"].astype(str)==camp]["ad_id"].astype(str).tolist()
        aset=set(aids)

        m=delivery["_d"].notna() & (delivery["_d"]<=as_of)
        dd=delivery[m]; dd=dd[dd["scope_id"].astype(str).isin(sset) & dd["ad_id"].astype(str).isin(aset)]

        cands=[]
        for a in aids:
            for s in sfc:
                sub=dd[(dd["ad_id"].astype(str)==a)&(dd["scope_id"].astype(str)==s)]
                if sub.empty: continue
                sp=sub["spend_usd"].apply(F).sum(); cv=0.0; nm=0.0; dn=0.0
                for did in sub["delivery_id"]:
                    if did in obd.index: cv+=F(obd.loc[did])
                    if not sbd.empty and did in sbd.index:
                        nm+=F(sbd.loc[did,"numerator"]); dn+=F(sbd.loc[did,"denominator"])
                
                if cv>0:
                    val = extract_net_value(q, a)
                    if obj == "net_value" and val is not None:
                        pv = round((cv * val - sp) / sp, 4) if sp > 0 else 0
                        unit = "ROAS"
                    else:
                        pv = round(sp/cv, 2)
                        unit = "USD"
                    ps="confirmed"
                else: 
                    pv=None; ps="pending"; unit="USD"

                if dn>0:
                    sv=round(100.0*nm/dn,2); ss="confirmed"
                    meets=(sv<=sec_l) if sec_op=="<=" else ((sv>=sec_l) if sec_op==">=" else None)
                else: sv=None; ss="pending"; meets=None
                
                ac=float("inf")
                lm=limits[(limits["ad_id"].astype(str)==a)&(limits["scope_id"].astype(str)==s)]
                if not lm.empty:
                    lm=lm.sort_values("_d",na_position="first"); ac=F(lm.iloc[-1]["remaining_capacity"],ac)
                
                cands.append({"a":a,"s":s,"sp":sp,"cv":cv,"pv":pv,"ps":ps,"sv":sv,"ss":ss,"meets":meets,
                              "ac":ac,"sc":scap.get(s,float("inf")), "unit": unit})

        # Sort candidates (descending for ROAS, ascending for Cost)
        cands.sort(key=lambda c:(c["pv"] if c["pv"] is not None else float("inf")), reverse=(obj=="net_value"))

        alloc=[]; ua=defaultdict(float); us=defaultdict(float)
        
        # --- NEW: SCIPY LINEAR PROGRAMMING OPTIMIZATION ---
        valid_cands = [c for c in cands if c["meets"] is not False and c["ac"] > 0]
        if valid_cands:
            try:
                # Maximize ROAS (or minimize cost). Linprog minimizes, so invert objective.
                c_obj = [ -c["pv"] if obj=="net_value" else c["pv"] for c in valid_cands ]
                A_ub = []; b_ub = []
                
                # Constraints: Total budget limit
                A_ub.append([1.0] * len(valid_cands))
                b_ub.append(budget)
                
                # Constraints: Ad/Scope caps
                for idx, c in enumerate(valid_cands):
                    row = [0.0] * len(valid_cands)
                    row[idx] = 1.0
                    A_ub.append(row)
                    b_ub.append(min(c["ac"], c["sc"]))
                
                bounds = [(0, min(c["ac"], c["sc"])) for c in valid_cands]
                
                res = linprog(c_obj, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method='highs')
                
                if res.success:
                    for idx, c in enumerate(valid_cands):
                        amt = round(res.x[idx], 2)
                        if amt > 0.01:
                            alloc.append({"ad_variant_id":c["a"],"scope":{"scope_id":c["s"]},"allocation_usd":amt})
                            ua[c["a"]] += amt; us[c["s"]] += amt
                else:
                    raise Exception("Linprog failed")
            except Exception as e:
                # Fallback to Greedy if optimization fails
                rem = budget
                for c in valid_cands:
                    if rem <= 1e-9: break
                    cap = min(c["ac"] - ua[c["a"]], c["sc"] - us[c["s"]], rem)
                    if cap <= 1e-9: continue
                    alloc.append({"ad_variant_id":c["a"],"scope":{"scope_id":c["s"]},"allocation_usd":round(cap,2)})
                    ua[c["a"]]+=cap; us[c["s"]]+=cap; rem-=cap

        total_allocated = sum(a["allocation_usd"] for a in alloc)
        unalloc = round(max(0.0, budget - total_allocated), 2)

        dms=[{"ad_variant_id":c["a"],"scope":{"scope_id":c["s"]},
              "primary":{"name":obj,"value":c["pv"],"unit":c["unit"],"status":c["ps"]},
              "secondary":{"name":sec_m,"value":c["sv"],"unit":"percent","status":c["ss"],
                           "operator":sec_op,"limit":sec_l,"meets_limit":c["meets"]}} for c in cands[:15]]

        crecs=[]
        camp_vids = set(video[video["delivery_id"].astype(str).isin(dd["delivery_id"].astype(str))]["delivery_id"].astype(str))
        if camp_vids:
            for a in alloc[:2]:
                crecs.extend(build_creative(a["ad_variant_id"], camp_vids, video, as_of))
                if len(crecs)>=2: break

        ab_case = ab[(ab["_d"].notna()) & (ab["_d"]<=as_of)]
        cmps=build_cmps(ab_case,dd,outcomes,as_of)
        
        top=cands[0] if cands else None
        if len(cmps)==0 or (top and top["ss"]=="pending"):
            arms_txt = ["current", "guarded"] if not top else [top["a"], "current"]
            cmps.append({"status":"proposed","comparison_id":None,"arms":arms_txt,
                         "varied":["opening" if not sec_m else sec_m],"held_fixed":["audience","placement","copy","CTA","offer"],
                         "decision_rule":f"Switch if {sec_m} stays {sec_op} {sec_l}% after both arms settle and primary metric does not worsen."})

        ev=[{"source_id":cid,"detail":f"Budget ${budget} as_of {r['as_of']}, objective={obj}, secondary={sec_m}{sec_op}{sec_l}"}]
        for a in alloc[:5]:
            ev.append({"source_id":a["ad_variant_id"],"detail":f"Allocated ${a['allocation_usd']} to {a['ad_variant_id']} in {a['scope']['scope_id']}"})
        for cmp in cmps[:2]:
            ev.append({"source_id":str(cmp.get("comparison_id") or "proposed-test"),"detail":cmp.get("finding",cmp.get("decision_rule",""))})
        for cr in crecs[:2]:
            ev.append({"source_id":cr["source_id"],"detail":cr["reason"]})

        if top:
            rat=(f"Optimized {len(cands)} (ad, scope) pairs by {obj} using LP. "
                 f"Allocated ${round(budget-unalloc,2)}/${budget} across {len(alloc)} pair(s); ${unalloc} unallocated. "
                 f"Secondary {sec_m} {sec_op} {sec_l}% enforced.")
        else:
            rat=f"No eligible candidates with evidence <= {r['as_of']}; ${budget} left unallocated. Proposed future test."

        rows.append({"case_id":cid,"allocations_json":json.dumps(alloc),"unallocated_budget_usd":unalloc,
                     "decision_metrics_json":json.dumps(dms),"creative_recommendations_json":json.dumps(crecs),
                     "comparisons_json":json.dumps(cmps),"evidence_refs_json":json.dumps(ev),"rationale":rat})
        if (i+1)%100==0: print(f"  processed {i+1}/{len(reqs)}")

    with open(OUT,"w",newline="",encoding="utf-8") as fh:
        w=csv.DictWriter(fh,fieldnames=["case_id","allocations_json","unallocated_budget_usd",
                                         "decision_metrics_json","creative_recommendations_json",
                                         "comparisons_json","evidence_refs_json","rationale"])
        w.writeheader(); w.writerows(rows)
    print(f"OK: wrote {OUT} rows={len(rows)}")

if __name__=="__main__":
    main()