def compute(db):
    import rclpy
    from std_msgs.msg import Empty

    # Initialisiere Publisher
    if not hasattr(compute, 'initialized'):
        rclpy.init(args=None)
        from rclpy.node import Node
        class DummyNode(Node):
            pass
        compute.node = DummyNode('isaac_trigger_node')
        compute.pub = compute.node.create_publisher(Empty, '/start_auto_drive', 1)
        compute.initialized = True

    # Sende Trigger
    msg = Empty()
    compute.pub.publish(msg)
    rclpy.spin_once(compute.node, timeout_sec=0.01)