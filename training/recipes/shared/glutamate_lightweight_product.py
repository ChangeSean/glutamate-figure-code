"""Smaller Product Cauchy models, nested in the current512 INITIAL basis only."""
import torch
from glutamate_init_activation_model import AblationField,tensor_sha


class LightweightProduct(AblationField):
    def __init__(self,units,seed=0,space_scale=4.,center_space=True):
        assert units in [64,128,256,512]
        super().__init__('A',seed,space_scale,center_space)
        self.units=int(units)
        # Keep the same firstR INITIAL factors; no trained checkpoint is used.
        if units<512:
            for name in ['w','b','l1','l2','d','beta']:
                setattr(self,name,torch.nn.Parameter(getattr(self,name).detach()[:units].clone()))
        assert sum(p.numel() for p in self.parameters())==16*units+1

    def initialize_observed_centres(self,coords,times,values,seed):
        torch.manual_seed(seed+20261024)
        with torch.no_grad():
            energy=values.detach().flatten().square()
            probability=.5/energy.numel()+.5*energy/energy.sum().clamp_min(1e-20)
            # Draw the old512-center sequence, then take the common prefix.
            ids=torch.multinomial(probability,512,replacement=True)[:self.units]
            q=torch.cat([coords[ids%len(coords)],times[ids//len(coords),None]],1)
            self.b.copy_(-self.features(q)*self.w)
        return {'initialization':'observed_intensity_mixture','activation':'trainable_cauchy',
            'units':self.units,'neural_parameters':16*self.units+1,'nested_initial_basis_from512':True,
            'trained_checkpoint_used':False,'centre_sha256':tensor_sha(q),
            'common_parameters':{k:tensor_sha(getattr(self,k)) for k in ['w','b','beta','beta0']},
            'intensity_access':True,'held_intensity_access':False}
