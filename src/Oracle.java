import it.unimi.dsi.webgraph.ASCIIGraph;
import it.unimi.dsi.webgraph.BVGraph;
import it.unimi.dsi.webgraph.LazyIntIterator;
import it.unimi.dsi.webgraph.NodeIterator;
import java.io.BufferedOutputStream;
import java.io.DataOutputStream;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.stream.Stream;

/** Write selected canonical adjacency lists and their global first arc ordinals. */
public final class Oracle {
    public static void main(String[] args) throws IOException {
        if (args.length != 3 && args.length != 4) throw new IllegalArgumentException("basename, sorted node list, output and optional census flag required");
        if (args[0].equals("--encode-ascii")) {
            BVGraph.store(ASCIIGraph.loadOffline(args[1]), args[2]);
            return;
        }

        boolean census = args.length == 4;
        if (census && !args[3].equals("--census")) throw new IllegalArgumentException("Unknown flag");
        int[] wanted;
        try (Stream<String> lines = Files.lines(Path.of(args[1]))) {
            wanted = lines.mapToInt(Integer::parseInt).toArray();
        }
        BVGraph graph = BVGraph.loadOffline(args[0]);
        for (int i = 0; i < wanted.length; i++) {
            if (wanted[i] < 0 || wanted[i] >= graph.numNodes() || (i > 0 && wanted[i] <= wanted[i-1])) {
                throw new IllegalArgumentException("invalid node list");
            }
        }
        long ordinal = 0;
        int selected = 0;
        long sum = 0, loops = 0;
        NodeIterator nodes = graph.nodeIterator();
        try (DataOutputStream out = new DataOutputStream(new BufferedOutputStream(Files.newOutputStream(Path.of(args[2]))))) {
            out.writeInt(0x57474231);
            out.writeInt(graph.numNodes());
            out.writeLong(graph.numArcs());
            out.writeInt(wanted.length);
            for (int expected = 0; expected < graph.numNodes(); expected++) {
                if (nodes.nextInt() != expected) throw new IOException("node order changed");
                int degree = nodes.outdegree();
                if (degree < 0) throw new IOException("negative degree");

                if (census) {
                    int[] successors = nodes.successorArray();
                    long rowSum = 0, rowLoops = 0;
                    for (int j = 0; j < degree; j++) {
                        int dest = successors[j];
                        rowSum += dest;
                        if (dest == expected) rowLoops++;
                    }
                    sum = Math.addExact(sum, rowSum);
                    loops += rowLoops;
                }
                if (selected < wanted.length && expected == wanted[selected]) {
                    out.writeInt(expected);
                    out.writeInt(degree);
                    out.writeLong(ordinal);
                    LazyIntIterator arcs = nodes.successors();
                    int previous = -1;
                    for (int j = 0; j < degree; j++) {
                        int dst = arcs.nextInt();
                        if (dst <= previous || dst >= graph.numNodes()) throw new IOException("invalid successor");
                        out.writeInt(dst);
                        previous = dst;
                    }
                    if (arcs.nextInt() != -1) throw new IOException("degree disagrees with iterator");
                    selected++;
                }
                ordinal = Math.addExact(ordinal, degree);
            }
            if (nodes.hasNext() || ordinal != graph.numArcs() || selected != wanted.length) {
                throw new IOException("incomplete source graph traversal");
            }
            if (census) {
                out.writeLong(ordinal);
                out.writeLong(sum);
                out.writeLong(loops);
            }
        }
    }
}
