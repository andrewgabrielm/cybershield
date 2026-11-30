try {
  import org.apache.spark.graphx._
  import org.apache.spark.sql.functions._
  import spark.implicits._

  val base = sys.env("CYBERSHIELD_HDFS_URI")
  val edgesDF = spark.read.parquet(base + "/graph/historical_edges")
  val verticesDF = spark.read.parquet(base + "/graph/historical_vertices")
  val vertices = verticesDF.select("vertex_id", "ip").rdd.map(r => (r.getLong(0), r.getString(1)))
  val edges = edgesDF.select("src_id", "dst_id", "flow_count").rdd.map(r => Edge(r.getLong(0), r.getLong(1), r.getLong(2)))
  val graph = Graph(vertices, edges, "unknown").cache()
  println(s"GraphX vertices=${graph.numVertices}, edges=${graph.numEdges}")

  val inDegree = graph.inDegrees.toDF("vertex_id", "in_degree")
  val outDegree = graph.outDegrees.toDF("vertex_id", "out_degree")
  val inWeight = graph.aggregateMessages[Long](ctx => ctx.sendToDst(ctx.attr), (a,b) => a+b).toDF("vertex_id", "in_flows")
  val outWeight = graph.aggregateMessages[Long](ctx => ctx.sendToSrc(ctx.attr), (a,b) => a+b).toDF("vertex_id", "out_flows")
  val ranks = graph.staticPageRank(10).vertices.toDF("vertex_id", "pagerank")
  val components = graph.connectedComponents().vertices.toDF("vertex_id", "component_id")

  val metrics = verticesDF
    .join(inDegree, Seq("vertex_id"), "left")
    .join(outDegree, Seq("vertex_id"), "left")
    .join(inWeight, Seq("vertex_id"), "left")
    .join(outWeight, Seq("vertex_id"), "left")
    .join(ranks, Seq("vertex_id"), "left")
    .join(components, Seq("vertex_id"), "left")
    .na.fill(0L, Seq("in_degree", "out_degree", "in_flows", "out_flows"))

  metrics.orderBy(desc("pagerank")).show(10, false)
  metrics.write.mode("overwrite").parquet(base + "/graph/historical_host_features")
  graph.unpersist()
  println("CYBERSHIELD_GRAPHX_SUCCESS")
} catch {
  case error: Throwable =>
    error.printStackTrace()
    System.exit(1)
}
