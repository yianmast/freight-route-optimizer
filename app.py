import math
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import lil_matrix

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
MAX_MULTISTOP_CORRIDOR_MILES=30.0

def miles(a,b):
    lat1,lon1,lat2,lon2=map(math.radians,[a[0],a[1],b[0],b[1]])
    h=math.sin((lat2-lat1)/2)**2+math.cos(lat1)*math.cos(lat2)*math.sin((lon2-lon1)/2)**2
    return 3958.76*2*math.asin(min(1,math.sqrt(h)))*FACTOR

def distance_to_segment(point,start,end):
    """Approximate miles from a point to the great-circle segment start -> end."""
    earth_radius=3958.76

    def unit_vector(coord):
        lat,lon=map(math.radians,coord)
        return np.array([math.cos(lat)*math.cos(lon),math.cos(lat)*math.sin(lon),math.sin(lat)])

    def angular_distance(a,b):
        return math.acos(float(np.clip(np.dot(a,b),-1.0,1.0)))

    a=unit_vector(start); b=unit_vector(end); p=unit_vector(point)
    normal=np.cross(a,b)
    normal_norm=np.linalg.norm(normal)
    if normal_norm<1e-12:
        return min(miles(point,start),miles(point,end))

    normal/=normal_norm
    projected=p-np.dot(p,normal)*normal
    projected_norm=np.linalg.norm(projected)
    if projected_norm<1e-12:
        return min(miles(point,start),miles(point,end))

    projected/=projected_norm
    segment_angle=angular_distance(a,b)
    best=float('inf')
    # The two projections are antipodal; retain the one that lies on the finite segment.
    for q in (projected,-projected):
        if angular_distance(a,q)+angular_distance(q,b)<=segment_angle+1e-7:
            best=min(best,angular_distance(p,q)*earth_radius*FACTOR)
    if math.isfinite(best):
        return best
    return min(miles(point,start),miles(point,end))


def build_multistop_route(group,coords):
    """Build an insertion-based route that ends at its farthest customer.

    Every stop must be within MAX_MULTISTOP_CORRIDOR_MILES of the direct
    warehouse-to-farthest-customer corridor. This prevents cross-country detours.
    """
    endpoint=max(group,key=lambda k:miles(ORIGIN[1:],coords[k]))
    if any(
        distance_to_segment(coords[k],ORIGIN[1:],coords[endpoint])>MAX_MULTISTOP_CORRIDOR_MILES
        for k in group
    ):
        return None

    # Start with the farthest destination, then insert the remaining stops
    # where they add the least distance. The farthest destination stays last.
    route_order=[endpoint]
    remaining=[k for k in group if k!=endpoint]
    remaining.sort(key=lambda k:miles(ORIGIN[1:],coords[k]),reverse=True)
    for k in remaining:
        best_position=0
        best_added=float('inf')
        for position in range(len(route_order)):
            previous=ORIGIN[1:] if position==0 else coords[route_order[position-1]]
            following=coords[route_order[position]]
            added=(miles(previous,coords[k])+miles(coords[k],following)-miles(previous,following))
            if added<best_added:
                best_added=added
                best_position=position
        route_order.insert(best_position,k)

    path=[ORIGIN[1:]]+[coords[k] for k in route_order]
    legs=[(a,b,'Multistop TL') for a,b in zip(path,path[1:])]
    total_miles=sum(miles(a,b) for a,b,_ in legs)
    return route_order,legs,total_miles

def ltl(distance,weight): return 1.23*(13+0.06*distance+0.056*weight)
def tl(distance): return 400+1.92686*distance

def generate(n,zone,low,avg,high,seed,min_pool_distance=100):
    """Generate sample orders while keeping customer locations away from the zone pool point."""
    rng=np.random.default_rng(seed)
    pool=POOLS[zone]
    # Leave a small buffer because each city location is jittered by up to roughly 8 miles.
    city_threshold=float(min_pool_distance)+(8 if min_pool_distance>0 else 0)
    places=[p for p in CITIES[zone] if miles(pool[1:],(p[3],p[4]))>=city_threshold]
    if not places:
        raise ValueError(
            f'No sample cities remain at least {min_pool_distance:.0f} miles from '
            f'the {pool[0]} pool point. Reduce the minimum pool distance.'
        )
    weights=np.array([p[5] for p in places],float)
    weights/=weights.sum()
    rows=[]
    for i in range(n):
        city,state,zipc,lat,lon,_=places[int(rng.choice(len(places),p=weights))]
        offset=int(rng.integers(0,12)); zipc=f'{min(99999,int(zipc)+offset):05d}'
        lat+=float(rng.uniform(-.07,.07)); lon+=float(rng.uniform(-.07,.07))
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
    """Set-partitioning MILP over a diverse, bounded collection of feasible routes."""
    df=df.copy(); n=len(df)
    baseline=[direct(r) for r in df.itertuples()]
    df['Direct_Cost']=[x[0] for x in baseline];df['Direct_Mode']=[x[1] for x in baseline]
    coords=[(float(r.Latitude),float(r.Longitude)) for r in df.itertuples()]
    pool=POOLS[zone]; pc=pool[1:]; rng=np.random.default_rng(2027)
    candidates=[]; seen=set()
    def add(mode,group,cost,legs,stops,route_order=None):
        key=(mode,tuple(sorted(group)))
        if key in seen:return
        seen.add(key)
        candidates.append(dict(mode=mode,group=list(group),route_order=list(route_order or group),cost=float(cost),legs=legs,stops=stops))
    for i,r in df.iterrows():
        add(r.Direct_Mode,[i],r.Direct_Cost,[(ORIGIN[1:],coords[i],r.Direct_Mode)],1)
    # Nearest-neighbor and randomized neighborhood proposals. Each order is a separate customer stop.
    for i in range(n):
        neighbors=sorted((j for j in range(n) if j!=i),key=lambda j:miles(coords[i],coords[j]))[:min(n-1,24)]
        for trial in range(14):
            order=neighbors.copy()
            if trial: rng.shuffle(order)
            group=[i];pallets=float(df.loc[i,'Pallets'])
            for j in order:
                if len(group)>=maxstops:break
                if pallets+df.loc[j,'Pallets']<=30:
                    proposed_group=group+[j]
                    route_data=build_multistop_route(proposed_group,coords)
                    if route_data is None:
                        continue
                    group=proposed_group
                    pallets+=float(df.loc[j,'Pallets'])
                    if len(group)>=2:
                        route_order,legs,path_miles=route_data
                        add(
                            'Multistop TL',group,tl(path_miles)+75*(len(group)-1),
                            legs,len(group),route_order=route_order
                        )
    # Pool linehaul plus individual local LTL legs; capacity constrained to 30 pallets.
    nearby=sorted(range(n),key=lambda j:miles(pc,coords[j]))
    for i in range(n):
        neighbors=sorted((j for j in nearby if j!=i),key=lambda j:miles(coords[i],coords[j]))[:24]
        for trial in range(10):
            order=neighbors.copy()
            if trial:rng.shuffle(order)
            group=[i];pallets=float(df.loc[i,'Pallets'])
            for j in order:
                if pallets+df.loc[j,'Pallets']<=30:
                    group.append(j);pallets+=float(df.loc[j,'Pallets'])
                    if len(group)>=2:
                        legs=[(ORIGIN[1:],pc,'Pool linehaul')]+[(pc,coords[k],'Pool local LTL') for k in group]
                        cost=tl(miles(ORIGIN[1:],pc))+sum(ltl(miles(pc,coords[k]),df.loc[k,'Weight']) for k in group)
                        add('Pool via '+pool[0],group,cost,legs,1+len(group))
    # Binary set partitioning: cover each order exactly once, minimize total freight cost.
    m=len(candidates); A=lil_matrix((n,m),dtype=float)
    for k,c in enumerate(candidates):
        for j in c['group']:A[j,k]=1
    result=milp(c=np.array([c['cost'] for c in candidates]),integrality=np.ones(m),bounds=Bounds(np.zeros(m),np.ones(m)),constraints=LinearConstraint(A.tocsr(),np.ones(n),np.ones(n)),options={'time_limit':25,'mip_rel_gap':.015})
    if result.x is None:raise RuntimeError('Optimization did not return a feasible plan. Try fewer orders.')
    selected=[c for c,x in zip(candidates,result.x) if x>.5]
    routes=[]
    for k,c in enumerate(selected,1):
        group=c['group']; legs=c['legs']; dist=sum(miles(a,b) for a,b,_ in legs if _!='Pool local LTL')
        routes.append(dict(Route_ID=f'R{k:03}',Mode=c['mode'],Orders=len(group),Pallets=int(df.loc[group,'Pallets'].sum()),Miles=round(dist),Stops=c['stops'],Cost=round(c['cost'],2),Savings=round(sum(df.loc[group,'Direct_Cost'])-c['cost'],2),Route=' → '.join([str(df.loc[j,'City']) for j in c.get('route_order',group)]),Order_IDs=', '.join(df.loc[group,'Order_ID'].astype(str))))
    return df,pd.DataFrame(routes),selected,result

def route_map(df,selected):
    fig=go.Figure(); colors={'LTL':'#16a34a','Partial TL':'#f59e0b','TL':'#dc2626','Multistop TL':'#7c3aed','Pool linehaul':'#2563eb','Pool local LTL':'#06b6d4'}
    shown=set()
    for route in selected:
        for a,b,mode in route['legs']:
            color=colors[mode]; legend=mode not in shown;shown.add(mode)
            fig.add_trace(go.Scattergeo(lon=[a[1],b[1]],lat=[a[0],b[0]],mode='lines',line=dict(width=2,color=color),name=mode,legendgroup=mode,showlegend=legend,hoverinfo='name'))
            # Arrowhead at 75% of each route segment, oriented in screen-relative coordinates.
            frac=.76; x=a[1]+frac*(b[1]-a[1]);y=a[0]+frac*(b[0]-a[0]);angle=np.degrees(np.arctan2(b[0]-a[0],(b[1]-a[1])*np.cos(np.radians(y))))
            fig.add_trace(go.Scattergeo(lon=[x],lat=[y],mode='markers',marker=dict(symbol='triangle-up',size=8,color=color,angle=90-angle),showlegend=False,hoverinfo='skip'))
    fig.add_trace(go.Scattergeo(lon=[ORIGIN[2]],lat=[ORIGIN[1]],mode='markers+text',marker=dict(size=15,color='black',symbol='star'),text=['Warehouse'],textposition='top center',name='Warehouse'))
    fig.add_trace(go.Scattergeo(lon=[p[2] for p in POOLS.values()],lat=[p[1] for p in POOLS.values()],mode='markers+text',marker=dict(size=11,color='#2563eb',symbol='diamond'),text=[p[0] for p in POOLS.values()],textposition='top center',name='Pool points'))
    fig.add_trace(go.Scattergeo(lon=df.Longitude,lat=df.Latitude,mode='markers',marker=dict(size=6,color='#111827',opacity=.7),text=df.Customer_Name+' | '+df.City+', '+df.State,hoverinfo='text',name='Customers'))
    fig.update_geos(scope='usa',projection_type='albers usa',showland=True,landcolor='#f1f5f9',showsubunits=True,subunitcolor='#cbd5e1')
    fig.update_layout(height=680,margin=dict(l=0,r=0,t=20,b=0),legend=dict(orientation='h',y=-.08))
    return fig

with st.sidebar:
    st.header('Scenario settings')
    zone=st.selectbox('Shipping zone',list(CITIES))
    count=st.number_input('Orders per day',min_value=1,max_value=500,value=90)
    low=st.number_input('Minimum pallet weight (lb)',min_value=1.,value=500.,step=50.)
    avg=st.number_input('Typical pallet weight (lb)',min_value=1.,value=1100.,step=50.)
    high=st.number_input('Maximum pallet weight (lb)',min_value=1.,value=1800.,step=50.)
    maxstops=st.slider('Maximum delivery stops per truckload',1,10,4)
    min_pool_distance=st.slider('Minimum customer distance from pool point (miles)',0,300,100,25)
    seed=st.number_input('Random seed',min_value=0,value=42)
    st.caption('Pallets: 4–12 per synthetic order. Capacity: 30 pallets per TL. Generated sample locations exclude city centers inside the selected pool radius.')
if not low<=avg<=high: st.error('Require minimum ≤ typical ≤ maximum pallet weight.');st.stop()
file=st.file_uploader('Upload orders (CSV or Excel), or use generated sample',type=['csv','xlsx'])
try:
    if file:
        raw=pd.read_csv(file,dtype={'ZIP':str}) if file.name.lower().endswith('.csv') else pd.read_excel(file,dtype={'ZIP':str})
        orders=normalize(raw,zone)
    else: orders=generate(count,zone,low,avg,high,seed,min_pool_distance)
    detail,routes,selected,solver=optimize(orders,zone,maxstops)
except Exception as e:st.error(str(e));st.stop()
base=detail.Direct_Cost.sum();total=routes.Cost.sum();saved=base-total
c1,c2,c3,c4=st.columns(4)
c1.metric('Orders',len(detail));c2.metric('Direct shipping',f'${base:,.0f}');c3.metric('Optimized estimate',f'${total:,.0f}');c4.metric('Estimated savings',f'${saved:,.0f}',f'{saved/base:.1%}' if base else None)
t1,t2,t3,t4=st.tabs(['Routes & savings','Route map','Orders','Assumptions'])
with t1:
    st.subheader('Recommended shipping plan')
    st.caption(f'Optimization status: {solver.message}')
    st.dataframe(routes,hide_index=True,use_container_width=True)
    st.download_button('Download routing plan CSV',routes.to_csv(index=False).encode(),'routing_plan.csv','text/csv')
    chart=routes.groupby('Mode',as_index=False).agg(Cost=('Cost','sum'),Orders=('Orders','sum'))
    st.plotly_chart(px.bar(chart,x='Mode',y='Cost',color='Mode',title='Cost by selected shipping mode'),use_container_width=True)
with t2:
    st.plotly_chart(route_map(detail,selected),use_container_width=True)
    st.caption('Arrows indicate approximate direction. Lines are schematic, not actual roads.')
with t3:
    st.dataframe(detail,hide_index=True,use_container_width=True)
    st.download_button('Download orders CSV',detail.to_csv(index=False).encode(),'orders.csv','text/csv')
    st.map(detail.rename(columns={'Latitude':'lat','Longitude':'lon'})[['lat','lon','Pallets']],size='Pallets')
with t4:
    st.markdown('''**Cost models**  
    LTL = `1.23 × (13 + 0.06 × miles + 0.056 × weight in lb)`  
    TL = `400 + 1.92686 × miles`  
    Partial TL = `80% × TL` for 9–18 pallets.  
    Direct LTL applies to **1–8 pallets** (including 8); direct TL to 19+ pallets, with additional trucks above 30.  
    Multistop TL = TL on total outbound path miles + **$75 per additional delivery stop** (first delivery included). Every stop must be within **30 approximate miles of the direct Chicago-to-farthest-stop corridor**; the farthest stop is last.  
    Pool = TL from Chicago to the zone pool + LTL from pool to each customer; **no handling charge**.  
    Distances use great-circle miles × **1.18 curvature factor**.  
    Generated sample customer cities are filtered by the selected minimum distance from the pool point; uploaded customer coordinates are not changed.  
    **Limitations:** Mixed-integer set-partitioning over generated candidate routes, not an exhaustive vehicle-routing solver. No driver hours, appointment windows, truck weight/cube limits, fuel surcharges, backhauls, pool capacity, or exact road network. The 30-mile corridor is measured against an approximate great-circle line, not a road-network route. All orders are assigned once. Each customer order counts as a distinct multistop delivery, even at the same ZIP. Solver time limit 25 seconds, relative gap target 1.5%. Weight distribution is triangular with typical weight as its mode, not its exact mean. Uploaded locations must be in the selected zone and either match the built-in cities or provide coordinates.''')
