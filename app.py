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
