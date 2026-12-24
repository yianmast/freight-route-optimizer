import math
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px

st.set_page_config(page_title='Freight Route Optimizer', layout='wide')
st.title('🚚 Chicago Freight Route Optimizer')
st.caption('Prototype: synthetic orders, approximate road miles, greedy consolidation and pool-point comparison. All costs are estimates.')
ORIGIN=('South Chicago, IL',41.70,-87.57)
# Four geographic shipping zones; each includes a designated pool point.
CITIES={
'West': [('Los Angeles','CA','90001',34.05,-118.24,8),('San Francisco','CA','94103',37.77,-122.42,6),('San Diego','CA','92101',32.72,-117.16,5),('Sacramento','CA','95814',38.58,-121.49,4),('Fresno','CA','93721',36.74,-119.78,3),('Phoenix','AZ','85004',33.45,-112.07,3),('Las Vegas','NV','89101',36.17,-115.14,2),('Seattle','WA','98101',47.61,-122.33,2),('Portland','OR','97204',45.52,-122.68,2),('Denver','CO','80202',39.74,-104.99,2)],
'South Central': [('Dallas','TX','75201',32.78,-96.80,8),('Houston','TX','77002',29.76,-95.37,8),('Austin','TX','78701',30.27,-97.74,5),('San Antonio','TX','78205',29.42,-98.49,5),('Fort Worth','TX','76102',32.75,-97.33,4),('El Paso','TX','79901',31.76,-106.49,3),('Oklahoma City','OK','73102',35.47,-97.52,2),('Tulsa','OK','74103',36.15,-95.99,2),('Little Rock','AR','72201',34.75,-92.29,2),('New Orleans','LA','70112',29.95,-90.07,2)],
'Northeast': [('Newark','NJ','07102',40.74,-74.17,8),('Jersey City','NJ','07302',40.72,-74.05,6),('Trenton','NJ','08608',40.22,-74.76,4),('New York','NY','10001',40.75,-73.99,6),('Philadelphia','PA','19102',39.95,-75.16,4),('Boston','MA','02108',42.36,-71.06,3),('Baltimore','MD','21201',39.29,-76.61,3),('Pittsburgh','PA','15222',40.44,-79.99,2),('Buffalo','NY','14202',42.89,-78.88,2),('Hartford','CT','06103',41.76,-72.68,2)],
'Southeast': [('Miami','FL','33101',25.77,-80.19,8),('Orlando','FL','32801',28.54,-81.38,7),('Tampa','FL','33602',27.95,-82.46,6),('Jacksonville','FL','32202',30.33,-81.66,5),('Fort Lauderdale','FL','33301',26.12,-80.14,4),('Atlanta','GA','30303',33.75,-84.39,4),('Charlotte','NC','28202',35.23,-80.84,3),('Nashville','TN','37219',36.16,-86.78,2),('Birmingham','AL','35203',33.52,-86.80,2),('Columbia','SC','29201',34.00,-81.03,2)]}
POOLS={'West':('Los Angeles, CA',34.05,-118.24),'South Central':('Dallas, TX',32.78,-96.80),'Northeast':('Newark, NJ',40.74,-74.17),'Southeast':('Orlando, FL',28.54,-81.38)}
FACTOR=1.18

def miles(a,b):
    lat1,lon1,lat2,lon2=map(math.radians,[a[0],a[1],b[0],b[1]])
    h=math.sin((lat2-lat1)/2)**2+math.cos(lat1)*math.cos(lat2)*math.sin((lon2-lon1)/2)**2
    return 3958.76*2*math.asin(min(1,math.sqrt(h)))*FACTOR

def ltl(distance,weight): return 1.23*(13+0.06*distance+0.056*weight)
def tl(distance): return 400+1.92686*distance

def generate(n,zone,low,avg,high,seed):
    rng=np.random.default_rng(seed); places=CITIES[zone]; weights=np.array([p[5] for p in places],float); weights/=weights.sum()
    rows=[]
    for i in range(n):
        city,state,zipc,lat,lon,_=places[int(rng.choice(len(places),p=weights))]
        pallets=int(rng.integers(4,13))
        # Triangular distribution with user-selected mode (mean target is approximate).
        pw=rng.triangular(low,avg,high,size=pallets)
        rows.append(dict(Order_ID=f'ORD-{i+1:04}',Customer_Name=f'Customer {int(rng.integers(1000,9999))}',City=city,State=state,ZIP=zipc,Latitude=lat,Longitude=lon,Pallets=pallets,Weight=round(float(pw.sum()),1),Cube=round(float(pallets*rng.uniform(45,75)),1),Cases=int(pallets*rng.integers(35,85))))
    return pd.DataFrame(rows)

def normalize(df,zone):
    aliases={'customer name':'Customer_Name','customer_name':'Customer_Name','city':'City','state':'State','zip':'ZIP','zipcode':'ZIP','zip code':'ZIP','weight':'Weight','pallets':'Pallets','cube':'Cube','case':'Cases','cases':'Cases','order id':'Order_ID','order_id':'Order_ID','latitude':'Latitude','longitude':'Longitude'}
    df=df.rename(columns={c:aliases.get(str(c).strip().lower(),c) for c in df.columns}).copy()
    required=['Customer_Name','City','State','ZIP','Weight','Pallets','Cube','Cases']
    missing=[c for c in required if c not in df]
    if missing: raise ValueError('Missing columns: '+', '.join(missing))
    for c in ['Weight','Pallets','Cube','Cases']: df[c]=pd.to_numeric(df[c],errors='coerce')
    if df[['Weight','Pallets','Cube','Cases']].isna().any().any() or (df[['Weight','Pallets','Cube','Cases']]<0).any().any() or (df.Pallets<=0).any(): raise ValueError('Weight, Pallets, Cube and Cases must be valid nonnegative numbers; pallets must be positive.')
    df['State']=df.State.astype(str).str.strip().str.upper(); df['City']=df.City.astype(str).str.strip(); df['ZIP']=df.ZIP.astype(str).str.replace(r'\.0$','',regex=True).str.zfill(5)
    lookup={(p[0].lower(),p[1]):(p[3],p[4]) for p in CITIES[zone]}
    if 'Latitude' not in df or 'Longitude' not in df:
        coords=[lookup.get((str(r.City).lower(),r.State),(np.nan,np.nan)) for r in df.itertuples()]
        df['Latitude']=[v[0] for v in coords];df['Longitude']=[v[1] for v in coords]
    df['Latitude']=pd.to_numeric(df.Latitude,errors='coerce');df['Longitude']=pd.to_numeric(df.Longitude,errors='coerce')
    if df[['Latitude','Longitude']].isna().any().any(): raise ValueError('Unknown city/state. Supply Latitude and Longitude columns for locations outside the built-in city list.')
    if 'Order_ID' not in df: df['Order_ID']=[f'ORD-{i+1:04}' for i in range(len(df))]
    if df.Order_ID.duplicated().any(): raise ValueError('Order_ID values must be unique.')
    if not df.State.isin([p[1] for p in CITIES[zone]]).all(): raise ValueError('Uploaded data contains states outside the selected zone.')
    return df.reset_index(drop=True)

def direct(row):
    d=miles(ORIGIN[1:],(row.Latitude,row.Longitude)); p=row.Pallets
    if p<=8: return ltl(d,row.Weight),'LTL'
    if p<=18: return .8*tl(d),'Partial TL'
    return math.ceil(p/30)*tl(d),'TL'

def optimize(df,zone,maxstops):
    df=df.copy(); baseline=[direct(r) for r in df.itertuples()];df['Direct_Cost']=[x[0] for x in baseline];df['Direct_Mode']=[x[1] for x in baseline]
    assigned=set(); routes=[]; pool=POOLS[zone]; poolcoord=pool[1:]
    # Candidate pool loads: linehaul TL to pool, then local LTL for each order.
    # Candidate multistops: nearest-neighbor path, capacity 30 pallets, maxstops distinct delivery locations.
    candidates=[]
    for i,r in df.iterrows():
        if r.Pallets>30: continue
        near=sorted([j for j,s in df.iterrows() if j!=i and s.Pallets<=30],key=lambda j:miles((r.Latitude,r.Longitude),(df.loc[j,'Latitude'],df.loc[j,'Longitude'])))
        group=[i];capacity=float(r.Pallets);locations={(r.City,r.State,r.ZIP)}
        for j in near:
            s=df.loc[j];loc=(s.City,s.State,s.ZIP)
            if capacity+s.Pallets<=30 and (loc in locations or len(locations)<maxstops):
                group.append(j);capacity+=s.Pallets;locations.add(loc)
        if len(group)>1:
            remaining=set(group);pos=ORIGIN[1:];path=0;stops=[]
            while remaining:
                nxt=min(remaining,key=lambda j:miles(pos,(df.loc[j,'Latitude'],df.loc[j,'Longitude'])))
                dest=(df.loc[nxt,'Latitude'],df.loc[nxt,'Longitude']);path+=miles(pos,dest);pos=dest;stops.append(nxt);remaining.remove(nxt)
            nstops=len(locations);cost=tl(path)+75*max(0,nstops-1)
            candidates.append(('Multistop TL',group,cost,path,nstops,' → '.join(dict.fromkeys(df.loc[j,'City'] for j in stops))))
    # Pool point groups are built by proximity to pool and packed to capacity.
    eligible=sorted(df.index,key=lambda j:miles(poolcoord,(df.loc[j,'Latitude'],df.loc[j,'Longitude'])))
    for start in eligible:
        group=[start];capacity=float(df.loc[start,'Pallets'])
        if capacity>30:continue
        for j in eligible:
            if j!=start and capacity+df.loc[j,'Pallets']<=30:
                group.append(j);capacity+=df.loc[j,'Pallets']
        if len(group)>1:
            dist=miles(ORIGIN[1:],poolcoord)
            cost=tl(dist)+sum(ltl(miles(poolcoord,(df.loc[j,'Latitude'],df.loc[j,'Longitude'])),df.loc[j,'Weight']) for j in group)
            candidates.append(('Pool via '+pool[0],group,cost,dist,1,pool[0]))
    # Select disjoint candidates by savings; recalculate partial group costs is not allowed.
    candidates.sort(key=lambda x:sum(df.loc[j,'Direct_Cost'] for j in x[1])-x[2],reverse=True)
    for mode,group,cost,dist,stops,path in candidates:
        saving=sum(df.loc[j,'Direct_Cost'] for j in group)-cost
        if saving<=0 or any(j in assigned for j in group):continue
        assigned.update(group);routes.append(dict(Mode=mode,Orders=len(group),Pallets=int(df.loc[group,'Pallets'].sum()),Miles=round(dist),Stops=stops,Cost=round(cost,2),Savings=round(saving,2),Route=path,Order_IDs=', '.join(df.loc[group,'Order_ID'].astype(str))))
    for j,r in df.iterrows():
        if j not in assigned:routes.append(dict(Mode=r.Direct_Mode,Orders=1,Pallets=int(r.Pallets),Miles=round(miles(ORIGIN[1:],(r.Latitude,r.Longitude))),Stops=1,Cost=round(r.Direct_Cost,2),Savings=0.,Route=r.City+', '+r.State,Order_IDs=str(r.Order_ID)))
    return df,pd.DataFrame(routes)

with st.sidebar:
    st.header('Scenario settings')
    zone=st.selectbox('Shipping zone',list(CITIES))
    count=st.number_input('Orders per day',min_value=1,max_value=500,value=90)
    low=st.number_input('Minimum pallet weight (lb)',min_value=1.,value=500.,step=50.)
    avg=st.number_input('Typical pallet weight (lb)',min_value=1.,value=1100.,step=50.)
    high=st.number_input('Maximum pallet weight (lb)',min_value=1.,value=1800.,step=50.)
    maxstops=st.slider('Maximum delivery stops per truckload',1,10,4)
    seed=st.number_input('Random seed',min_value=0,value=42)
    st.caption('Pallets: 4–12 per synthetic order. Capacity: 30 pallets per TL. Zones are illustrative.')
if not low<=avg<=high: st.error('Require minimum ≤ typical ≤ maximum pallet weight.');st.stop()
file=st.file_uploader('Upload orders (CSV or Excel), or use generated sample',type=['csv','xlsx'])
try:
    if file:
        raw=pd.read_csv(file,dtype={'ZIP':str}) if file.name.lower().endswith('.csv') else pd.read_excel(file,dtype={'ZIP':str})
        orders=normalize(raw,zone)
    else: orders=generate(count,zone,low,avg,high,seed)
    detail,routes=optimize(orders,zone,maxstops)
except Exception as e:st.error(str(e));st.stop()
base=detail.Direct_Cost.sum();total=routes.Cost.sum();saved=base-total
c1,c2,c3,c4=st.columns(4)
c1.metric('Orders',len(detail));c2.metric('Direct shipping',f'${base:,.0f}');c3.metric('Optimized estimate',f'${total:,.0f}');c4.metric('Estimated savings',f'${saved:,.0f}',f'{saved/base:.1%}' if base else None)
t1,t2,t3=st.tabs(['Routes & savings','Orders & map','Assumptions'])
with t1:
    st.subheader('Recommended shipping plan')
    st.dataframe(routes,hide_index=True,use_container_width=True)
    st.download_button('Download routing plan CSV',routes.to_csv(index=False).encode(),'routing_plan.csv','text/csv')
    chart=routes.groupby('Mode',as_index=False).agg(Cost=('Cost','sum'),Orders=('Orders','sum'))
    st.plotly_chart(px.bar(chart,x='Mode',y='Cost',color='Mode',title='Cost by selected shipping mode'),use_container_width=True)
with t2:
    st.dataframe(detail,hide_index=True,use_container_width=True)
    st.download_button('Download orders CSV',detail.to_csv(index=False).encode(),'orders.csv','text/csv')
    st.map(detail.rename(columns={'Latitude':'lat','Longitude':'lon'})[['lat','lon','Pallets']],size='Pallets')
with t3:
    st.markdown('''**Cost models**  
    LTL = `1.23 × (13 + 0.06 × miles + 0.056 × weight in lb)`  
    TL = `400 + 1.92686 × miles`  
    Partial TL = `80% × TL` for 9–18 pallets.  
    Direct LTL applies to **1–8 pallets** (including 8); direct TL to 19+ pallets, with additional trucks above 30.  
    Multistop TL = TL on total outbound path miles + **$75 per additional delivery stop** (first delivery included).  
    Pool = TL from Chicago to the zone pool + LTL from pool to each customer; **no handling charge**.  
    Distances use great-circle miles × **1.18 curvature factor**.  
    **Limitations:** Greedy candidate generation, not a globally optimal vehicle-routing solver. No driver hours, appointment windows, truck weight/cube limits, fuel surcharges, backhauls, pool capacity, or exact road network. All orders are assigned once. Weight distribution is triangular with typical weight as its mode, not its exact mean. Uploaded locations must be in the selected zone and either match the built-in cities or provide coordinates.''')
