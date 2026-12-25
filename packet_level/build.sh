#!/bin/bash
# Compile the packet-level scenario against the ns-3 installed by "pip install ns3".
set -e
NS=$(python3 -c "import ns3, os; print(os.path.dirname(ns3.__file__))" 2>/dev/null || true)
[ -d "$NS/include" ] || NS=$(python3 -c "import site,glob; print([p for p in glob.glob(site.getsitepackages()[0].replace('site-packages','*-packages')+'/ns3') if __import__('os').path.isdir(p+'/include')][0])")
[ -d "$NS/include" ] || NS=$(dirname $(find / -name olsr-routing-protocol.h -path "*ns3/include*" 2>/dev/null | head -1))/../..
L=$NS/lib64; [ -d "$L" ] || L=$NS/lib
V=$(ls $L | grep -o 'libns3\.[0-9]*-core' | head -1 | sed 's/lib//; s/-core//')
cd "$(dirname "$0")"
g++ -std=c++20 -O2 -I$NS/include fanet_pkt.cc -o fanet_pkt -L$L -Wl,-rpath,$L \
  $(for m in core network internet mobility wifi propagation applications olsr aodv flow-monitor energy spectrum antenna stats traffic-control bridge; do echo -l$V-$m; done)
echo "built: $(pwd)/fanet_pkt  (ns-3 from $NS)"
