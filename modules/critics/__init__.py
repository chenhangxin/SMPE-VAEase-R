from .coma import COMACritic
from .centralV import CentralVCritic
from .centralQ import CentralQCritic
from .centralQV import CentralQVCritic
from .centralV_ns import CentralVCriticNS
from .maddpg_ns import MADDPGCriticNS
from .ac import ACCritic
REGISTRY = {}

REGISTRY["coma_critic"] = COMACritic
REGISTRY["cv_critic"] = CentralVCritic
REGISTRY["cq_critic"] = CentralQCritic
REGISTRY["cqv_critic"] = CentralQVCritic
REGISTRY["cv_critic_ns"] = CentralVCriticNS
REGISTRY["maddpg_critic_ns"] = MADDPGCriticNS
REGISTRY["ac_critic"] = ACCritic


