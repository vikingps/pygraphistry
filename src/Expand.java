import it.unimi.dsi.webgraph.BVGraph;
import it.unimi.dsi.webgraph.NodeIterator;
import java.io.*;
import java.nio.file.*;

/** Convert one verified ordered BVGraph snapshot to ordinary and group-varint adjacency. */
public final class Expand {
    private static final class Sink implements AutoCloseable {
        final BufferedOutputStream out;
        long size;
        Sink(Path path) throws IOException { out = new BufferedOutputStream(Files.newOutputStream(path), 1 << 20); }
        void bytes(byte[] a, int n) throws IOException { out.write(a, 0, n); size += n; }
        final byte[] scratch = new byte[8];
        void offset(long n) throws IOException {
            for (int k = 0; k < 8; k++) scratch[k] = (byte)(n >>> (8*k));
            bytes(scratch, 8);
        }
        public void close() throws IOException { out.close(); }
    }
    public static void main(String[] args) throws Exception {
        Path output = Paths.get(args[1]);
        Files.createDirectories(output);
        if (Files.exists(output.resolve("complete"))) throw new IOException("prepared output already complete");
        long started = System.nanoTime();
        BVGraph graph = BVGraph.loadOffline(args[0]);
        long edges = 0, compressedBytes, loops = 0;
        int maxDegree = 0, maxNode = -1;
        try (Sink raw = new Sink(output.resolve("dest.u32"));
             Sink compressed = new Sink(output.resolve("pack.bin"));
             Sink ptr = new Sink(output.resolve("edge.u64"));
             Sink byteptr = new Sink(output.resolve("byte.u64"))) {
            NodeIterator it = graph.nodeIterator();
            byte[] words = new byte[128], group = new byte[136];
            ptr.offset(0); byteptr.offset(0);
            for (int i = 0; i < graph.numNodes(); i++) {
                if (i % 250000 == 0 && Files.getFileStore(output).getUsableSpace() < (21L << 30))
                    throw new IOException("storage reserve reached");
                if (it.nextInt() != i) throw new IOException("node order");
                int degree = it.outdegree();
                int[] successors = it.successorArray();
                if (degree > maxDegree) { maxDegree = degree; maxNode = i; }
                int previous = -1;
                for (int j = 0; j < degree; j += 32) {
                    int count = Math.min(32, degree - j);
                    int headers = (count + 3) / 4;
                    int pos = headers;
                    java.util.Arrays.fill(group, 0, headers, (byte)0);
                    for (int lane = 0; lane < count; lane++) {
                        int dst = successors[j+lane];
                        if (dst <= previous || dst >= graph.numNodes()) throw new IOException("unexpected destination");
                        if (dst == i) loops++;
                        int gap = lane == 0 ? dst : dst - previous;
                        previous = dst;
                        int length = Math.max(1, (39 - Integer.numberOfLeadingZeros(gap)) / 8);
                        group[lane/4] |= (byte)((length-1) << (2*(lane%4)));
                        for (int k = 0; k < length; k++) group[pos++] = (byte)(gap >>> (8*k));
                        for (int k = 0; k < 4; k++) words[4*lane+k] = (byte)(dst >>> (8*k));
                    }
                    raw.bytes(words, 4*count); compressed.bytes(group, pos);
                }
                edges += degree; ptr.offset(edges); byteptr.offset(compressed.size);
            }
            if (edges != graph.numArcs() || it.hasNext()) throw new IOException("arc count mismatch");
            compressedBytes = compressed.size;
        }
        String receipt = String.format(java.util.Locale.ROOT,
            "{\"nodes\":%d,\"arcs\":%d,\"loops\":%d,\"max_degree\":%d,\"max_node\":%d,\"packed_bytes\":%d,\"seconds\":%.6f}%n",
            graph.numNodes(), edges, loops, maxDegree, maxNode, compressedBytes, (System.nanoTime()-started)/1e9);
        Files.writeString(output.resolve("complete"), receipt);
        System.out.print(receipt);
    }
}
