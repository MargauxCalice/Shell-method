import numpy as np


def gaussian_prob(d,param_list):
        """
        Compute the Gaussian probability
        
        Args:
            d (float): distance (microns)
            param_list (list): contains sigma (float) which is the spatial spread of the Gaussian function (microns), and the Gaussian peak for d=0. The format is: param_list=[sigma,peak_p]
          
        Returns:
            float: probability at the given d distance according to the Gaussian parameters
            
        """
        return param_list[1] * np.exp(-(d ** 2) / (2 * param_list[0] ** 2))
    
def exponential_prob(d,param_list):
        """
        Compute a decreasing exponential probability
        
        Args:
            d (float): distance (microns)
            param_list (list): contains sigma (float) which is the spatial spread of the exponential function (microns), and the exponential peak for d=0. The format is: param_list=[sigma,peak_p]
            
        Returns:
            float: probability at the given d distance according to the exponential parameters
            
        """
        return param_list[1]*np.exp(-d/param_list[0])
        
if __name__ == "__main__":
    d=50
    sigma=100
    peak_p=0.6148
    y=gaussian_prob(d,[sigma,peak_p])

