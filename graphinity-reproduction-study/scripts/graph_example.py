"""Export one fixed measured lysozyme graph pair for the manuscript schematic."""
from graphs import pairs
from common import RESULT, write
key = "1DQJ_WH98A"
wt, mutant, _ = pairs()[key]
rows = []
for name, graph in [("WT",wt),("Alanine model",mutant)]:
    types, coords, edges, cross = graph
    for (i,j),bit in zip(edges.T.tolist(),cross.tolist()):
        if i < j:
            x,y,z = coords[i].tolist()
            u,v,w = coords[j].tolist()
            rows.append(dict(state=name, cross=bit, i=i, j=j, x=x,y=y,z=z,u=u,v=v,w=w))
write(RESULT/"graph_example.csv",rows)
