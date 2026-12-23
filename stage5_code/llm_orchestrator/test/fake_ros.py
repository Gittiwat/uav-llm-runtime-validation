"""Minimal stand-ins for rclpy and ROS message modules so orchestrator_node can
be imported and driven offline (no ROS installation needed). Used only by the
offline tests in this folder; never imported by the package itself."""
import sys
import types


class _Obj:
    def __init__(self, **kw):
        self.__dict__.update(kw)


class _Pos:
    def __init__(self):
        self.x = self.y = self.z = 0.0


class _Quat:
    def __init__(self):
        self.x = self.y = self.z = 0.0
        self.w = 1.0


class PoseStamped:
    def __init__(self):
        self.header = _Obj(frame_id='', stamp=None)
        self.pose = _Obj(position=_Pos(), orientation=_Quat())


class Odometry:
    def __init__(self, x=0.0, y=0.0, z=1.0):
        p = _Pos()
        p.x, p.y, p.z = x, y, z
        self.pose = _Obj(pose=_Obj(position=p))


class PointCloud2:
    pass


class _Logger:
    def __init__(self, sink):
        self.sink = sink

    def info(self, m):
        self.sink.append(('I', m))

    def warn(self, m):
        self.sink.append(('W', m))

    warning = warn

    def error(self, m):
        self.sink.append(('E', m))


class _Param:
    def __init__(self, v):
        self.value = v


class _Clock:
    def now(self):
        return _Obj(nanoseconds=0, to_msg=lambda: None)


class Node:
    PARAM_OVERRIDES = {}

    def __init__(self, name):
        self._params = {}
        self.log_lines = []
        self.publishers = {}
        self.subs = {}

    def declare_parameter(self, name, default):
        self._params[name] = Node.PARAM_OVERRIDES.get(name, default)

    def get_parameter(self, name):
        return _Param(self._params[name])

    def get_logger(self):
        return _Logger(self.log_lines)

    def get_clock(self):
        return _Clock()

    def create_publisher(self, msg_type, topic, qos):
        pub = _Obj(publish=lambda m: None)
        self.publishers[topic] = pub
        return pub

    def create_subscription(self, msg_type, topic, cb, qos):
        self.subs[topic] = cb

    def create_timer(self, period, cb):
        return None

    def destroy_node(self):
        pass


def install():
    rclpy = types.ModuleType('rclpy')
    rclpy.init = lambda *a, **k: None
    rclpy.shutdown = lambda *a, **k: None
    rclpy.spin = lambda *a, **k: None
    rclpy.ok = lambda: True
    node = types.ModuleType('rclpy.node')
    node.Node = Node
    qos = types.ModuleType('rclpy.qos')
    for n in ('QoSDurabilityPolicy', 'QoSHistoryPolicy', 'QoSReliabilityPolicy'):
        setattr(qos, n, _Obj(KEEP_LAST=1, RELIABLE=1, TRANSIENT_LOCAL=1,
                             VOLATILE=1, BEST_EFFORT=1))
    qos.QoSProfile = lambda **kw: _Obj(**kw)
    rclpy.node, rclpy.qos = node, qos
    gm = types.ModuleType('geometry_msgs'); gmm = types.ModuleType('geometry_msgs.msg')
    gmm.PoseStamped = PoseStamped; gm.msg = gmm
    nm = types.ModuleType('nav_msgs'); nmm = types.ModuleType('nav_msgs.msg')
    nmm.Odometry = Odometry; nm.msg = nmm
    sm = types.ModuleType('sensor_msgs'); smm = types.ModuleType('sensor_msgs.msg')
    smm.PointCloud2 = PointCloud2; sm.msg = smm
    sys.modules.update({'rclpy': rclpy, 'rclpy.node': node, 'rclpy.qos': qos,
                        'geometry_msgs': gm, 'geometry_msgs.msg': gmm,
                        'nav_msgs': nm, 'nav_msgs.msg': nmm,
                        'sensor_msgs': sm, 'sensor_msgs.msg': smm})
