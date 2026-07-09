import numpy as np
import scipy as sci
import matplotlib.pyplot as plt
import speckit as sk
import pathlib

class IQ():
    def __init__(self,
                 data_path, 
                 test_channel=2, 
                 ref_channel=1, 
                 units='cyc',
                 fc=0.1,
                 order=2,
                 V2Hz = 44.77e6,
                 drive_channel=3):
        if type(data_path)==str:
            data_path = pathlib.Path(data_path)
        if data_path.suffix=='.npy':
            self.data_path = data_path.stem
            self.data_file = data_path
            self.param_file = pathlib.Path(data_path.with_suffix('.txt'))
        elif len(str(data_path).split('.'))==1:
            self.data_path = data_path
            self.data_file = pathlib.Path(data_path.with_suffix('.npy'))
            self.param_file = pathlib.Path(data_path.with_suffix('.txt'))
        
        self.__c = 299792458
        self.data = np.load(self.data_file)
        self.t = self.data['Time (s)']
        self.__getParams(drive_channel=drive_channel)
        self.__demodulate(test_channel=test_channel, ref_channel=ref_channel, units=units)
        self.__getIQ(order=order, fc=fc)
        self.set_V2Hz(V2Hz)

    def __getParams(self, drive_channel):
        self.__fs_flag = False
        self.__f_mod_flag = False
        self.__V_mod_flag=False
        with self.param_file.open('r') as file:
            param_list = file.readlines()
        for line in param_list:
            if 'Acquisition rate' in line:
                self.fs = float(line.split(' ')[4])
                self.__fs_flag = True
            if f'Output {drive_channel}' in line:
                token = line.split(',')
                if token[2].split(' ')[2]=='mVpp':
                    A = 1e-3
                elif token[2].split(' ')[2]=='Vpp':
                    A=1
                self.f_mod = float(token[1].split(' ')[1])
                self.__f_mod_flag = True
                self.V_mod = A*float(token[2].split(' ')[1])/2
                self.__V_mod_flag = True
        if not self.__fs_flag:
            self.fs = 0
        if not self.__f_mod_flag:
            self.f_mod = 0
        if not self.__V_mod_flag:
            self.V_mod = 0

    def __demodulate(self, test_channel, ref_channel, units):
        self.__demux_flag = False
        #print(self.__f_mod_flag)
        if self.__f_mod_flag:
            if units == 'cyc':
                A = 2*np.pi
            elif units == 'rad':
                A = 1
            else:
                raise Exception('Incorrect units for phase data')
            ref_key = f'Input {ref_channel} Phase ({units})'
            test_key = f'Input {test_channel} Phase ({units})'
            if ref_channel == 0:
                self.phi = A*(self.data[test_key])
            elif test_channel == 0:
                self.phi  = A*(self.data[ref_key])
            else: 
                self.phi = A*(self.data[test_key] - self.data[ref_key])

            self.demux_cos = np.cos(2*np.pi*self.f_mod*self.t)*self.phi
            self.demux_sin = np.sin(2*np.pi*self.f_mod*self.t)*self.phi
            self.__demux_flag = True

    def __getIQ(self, order, fc):
        self.__phi_flag = False
        if self.__demux_flag:
            self.filt = sci.signal.butter(order, fc, fs=self.fs, output='sos')
            self.I = sci.signal.sosfilt(self.filt, self.demux_cos)
            self.Q = sci.signal.sosfilt(self.filt, self.demux_sin)
            self.amp = 2*np.sqrt(pow(self.I,2)+pow(self.Q,2))
            self.phi_amp = np.mean(self.amp)
            self.phi_std = np.std(self.amp)
            self.__phi_flag = True

    def getIQ(self, test_channel=1, ref_channel=2, units='cyc', order=2, fc=0.1):
        self.__demodulate(test_channel=test_channel, ref_channel=ref_channel, units=units)
        self.__getIQ(order=order, fc=fc)

    def set_V2Hz(self, val):
        self.V2Hz = val

    def set_f_mod(self, val):
        self.f_mod = val
        self.__f_mod_flag = True

    def set_V_mod(self, val):
        self.V_mod = val
        self.__V_mod_flag = True

    def cut(self, t1, t2):
        if self.__phi_flag:
            if (t1 >= self.t[0]) and (t2 <= self.t[-1]) and (t1 < t2):
                N1 = int(t1*self.fs)
                N2 = int(t2*self.fs)
                self.phi = self.phi[N1:N2]
                self.t = self.t[N1:N2]
                self.amp = self.amp[N1:N2]
                self.I = self.I[N1:N2]
                self.Q = self.Q[N1:N2]

    def calcOPD(self):
        if self.__phi_flag:
            self.mod_amp = self.V2Hz*self.V_mod
            self.OPD = self.phi_amp/self.mod_amp*self.__c/(2*np.pi)
            self.OPD_std = self.phi_std/self.mod_amp*self.__c/(2*np.pi)
            print(f'OPD: {round(self.OPD*1e3,4)} mm +/- {round(self.OPD_std*1e3,4)} mm \n')
    
    def plot(self, which):
        if which == 'amp':
            plt.plot(self.t, self.amp)
            plt.grid()
            plt.xlabel('Time (s)')
            plt.ylabel(f'{r'$\phi$'} (rad)')
            plt.show()
        elif which == 'I':
            plt.plot(self.t, self.I)
            plt.grid()
            plt.xlabel('Time (s)')
            plt.ylabel(f'I (V)')
            plt.show()
        elif which == 'Q':
            plt.plot(self.t, self.Q)
            plt.grid()
            plt.xlabel('Time (s)')
            plt.ylabel(f'Q (V)')
            plt.show()
        
    def calcV2Hz(self, L, n=1):
        self.V2Hz = self.phi_amp/self.V_mod*self.__c/(2*np.pi*n*L)
        self.mod_amp = self.V2Hz*self.V_mod
        self.V2Hz_std = self.phi_std/self.V_mod*self.__c/(2*np.pi*n*L)
        print(f'V2Hz: {round(self.V2Hz*1e-6,4)} MHz/V +/- {round(self.V2Hz_std*1e-6,4)} MHz')
