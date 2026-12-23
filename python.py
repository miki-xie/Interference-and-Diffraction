import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit


# ==================== SINGLE SLITS ====================

# Determines variables
# All distances in calculations are in metres; intensity signal is in volts.
L = 0.325
uL = 0.007
wavelength = 650e-9
ua_nominal = 0.005e-3
ud_nominal = 0.01e-3
ux_cursor = None

#Def the single mode using sinx/x
def single_model(x, A, x0, a, background):
    sin_theta = (x - x0) / np.sqrt(L**2 + (x - x0)**2)
    return A * np.sinc(a * sin_theta / wavelength)**2 + background


# ===== Single slit 0.04 mm =====
print('\nSINGLE 0.04 mm')

#import data
data = np.loadtxt('0.04signledata.txt', skiprows=2)
x, I = data[:, 0], data[:, 1]
x0_guess = 0.0455
view_half_width = 0.012
a_nominal = 0.04e-3

# Background window, chosen away from fringes
mask = (x > 0.005) & (x < 0.02)
I_background = I[mask]
B_background = np.sum(I_background) / len(I_background)
uI = np.sqrt(np.sum((I_background - B_background)**2)
             / (len(I_background) - 1))
print('Background window (m):', 0.005, 0.02)
print('Background mean (V):', B_background)
print('Estimated single-reading background noise uI (V):', uI)

# METHOD 1: each measured feature gives one estimate; then take the mean.
x0_cursor = 0.0455
x_features = np.array([0.0422, 0.0394, 0.036, 0.033, 0.0485, 0.0518, 0.0552, 0.0582])
orders = np.array([1, 2, 3, 4, 1, 2, 3, 4])
l = abs(x_features - x0_cursor)
estimates = orders * wavelength * np.sqrt(L**2 + l**2) / l
a_manual = np.sum(estimates) / len(estimates)
print('Cursor a estimates (mm):', estimates * 1000)
print('Mean cursor a (mm):', a_manual * 1000)

# Keep the common L and x0 contributions correlated when averaging.
g_l = -orders * wavelength * L**2 / (l**2 * np.sqrt(L**2 + l**2))
g_L = orders * wavelength * L / (l * np.sqrt(L**2 + l**2))
g_x0 = -g_l * (x_features - x0_cursor) / l
u_a_manual_L = abs(np.sum(g_L) / len(l)) * uL
print('Cursor a: L-only uncertainty (mm):', u_a_manual_L * 1000)
if ux_cursor is not None:
    u_a_manual = np.sqrt(
        ux_cursor**2 * (np.sum(g_l**2) + np.sum(g_x0)**2) / len(l)**2
        + u_a_manual_L**2)
    print('Cursor a: combined uncertainty (mm):', u_a_manual * 1000)
else:
    print('Cursor a: total uncertainty pending ux_cursor; L-only is NOT total.')

# Original fit with a free CONSTANT background (already a model parameter).
popt, pcov = curve_fit(single_model, x, I,
                       p0=[2.4, x0_guess, wavelength * L / 0.0032, B_background],
                       sigma=uI, absolute_sigma=True)
A, x0, a, background = popt
uA, ux0, ua_fit, ubackground = np.sqrt(np.diag(pcov))
ua = np.sqrt(ua_fit**2 + (a * uL / L)**2)
residuals = I - single_model(x, A, x0, a, background)

#calculation of slit width, separation and reduced chi-squared
print('Original a +/- u(a) (mm), fit + L:', a * 1000, ua * 1000)
print('Original fitted background +/- u (V):', background, ubackground)
print('Original a - nominal, combined uncertainty (mm):',
      (a - a_nominal) * 1000, np.sqrt(ua**2 + ua_nominal**2) * 1000)
print('Original RMS residual (V):', np.sqrt(np.sum(residuals**2) / len(x)))
print('Reduced chi-squared, original:', np.sum((residuals/uI)**2)/(len(x)-len(popt)))

# plot fitting
x_fit = np.linspace(x0_guess - view_half_width, x0_guess + view_half_width, 3000)
plt.figure(figsize=(8, 5.5))
plt.errorbar(x, I, yerr=uI, fmt='o', color='navy', markersize=2,
             capsize=1, label='Measurements (background SD error bars)')

#plot method 2
plt.plot(x_fit, single_model(x_fit, A, x0, a, background), color='darkorange', label='Method 2: curve_fit')

#plot method 1
plt.plot(x_fit, single_model(x_fit, max(I)-B_background, x0_cursor, a_manual, B_background),
         color='purple', linestyle='--', label='Method 1: mean cursor width (simulation)')
plt.xlim(x0_guess - view_half_width, x0_guess + view_half_width)
plt.xlabel('Sensor position, x (m)')
plt.ylabel('Light intensity signal (V)')
plt.title('Single slit: nominal a = 0.04 mm')
plt.legend(fontsize=8)
plt.tight_layout()
plt.savefig('single_0p04_fit.png', dpi=300)

# plot residuals
plt.figure(figsize=(8, 4.8))
plt.errorbar(x, residuals, yerr=uI, fmt='o', markersize=2, capsize=1,
             color='navy', label='Residuals: data - curve_fit')
plt.axhline(0, color='darkorange', linestyle='--', label='Zero residual')
plt.xlim(x0_guess - view_half_width, x0_guess + view_half_width)
plt.xlabel('Sensor position, x (m)')
plt.ylabel('Residual: measured - model (V)')
plt.title('Single slit: nominal a = 0.04 mm')
plt.legend(fontsize=8)
plt.tight_layout()
plt.savefig('single_0p04_residuals.png', dpi=300)


# ===== Single slit 0.08 mm =====
print('\nSINGLE 0.08 mm')

#import data
data = np.loadtxt('0.08singledata.txt', skiprows=2)
x, I = data[:, 0], data[:, 1]
x0_guess = 0.06544
view_half_width = 0.006
a_nominal = 0.08e-3

# Background window, chosen away from fringes 
mask = (x > 0.005) & (x < 0.02)
I_background = I[mask]
B_background = np.sum(I_background) / len(I_background)
uI = np.sqrt(np.sum((I_background - B_background)**2)
             / (len(I_background) - 1))
print('Background window (m):', 0.005, 0.02)
print('Background mean (V):', B_background)
print('Estimated single-reading background noise uI (V):', uI)

# METHOD 1: each measured feature gives one estimate; then take the mean.
x0_cursor = 0.06544
x_features = np.array([0.0635, 0.0618, 0.06035, 0.059, 0.0669, 0.0685, 0.0711, 0.0718])
orders = np.array([1, 2, 3, 4, 1, 2, 3, 4])
l = abs(x_features - x0_cursor)
estimates = orders * wavelength * np.sqrt(L**2 + l**2) / l
a_manual = np.sum(estimates) / len(estimates)
print('Cursor a estimates (mm):', estimates * 1000)
print('Mean cursor a (mm):', a_manual * 1000)

# Keep the common L and x0 contributions correlated when averaging.
g_l = -orders * wavelength * L**2 / (l**2 * np.sqrt(L**2 + l**2))
g_L = orders * wavelength * L / (l * np.sqrt(L**2 + l**2))
g_x0 = -g_l * (x_features - x0_cursor) / l
u_a_manual_L = abs(np.sum(g_L) / len(l)) * uL
print('Cursor a: L-only uncertainty (mm):', u_a_manual_L * 1000)
if ux_cursor is not None:
    u_a_manual = np.sqrt(
        ux_cursor**2 * (np.sum(g_l**2) + np.sum(g_x0)**2) / len(l)**2
        + u_a_manual_L**2)
    print('Cursor a: combined uncertainty (mm):', u_a_manual * 1000)
else:
    print('Cursor a: total uncertainty pending ux_cursor; L-only is NOT total.')

# Original fit with a free CONSTANT background 
popt, pcov = curve_fit(single_model, x, I,
                       p0=[0.66, x0_guess, wavelength * L / 0.0017, B_background],
                       sigma=uI, absolute_sigma=True)
A, x0, a, background = popt
uA, ux0, ua_fit, ubackground = np.sqrt(np.diag(pcov))
ua = np.sqrt(ua_fit**2 + (a * uL / L)**2)
residuals = I - single_model(x, A, x0, a, background)

#calculation of slit width, separation and reduced chi-squared
print('Original a +/- u(a) (mm), fit + L:', a * 1000, ua * 1000)
print('Original fitted background +/- u (V):', background, ubackground)
print('Original a - nominal, combined uncertainty (mm):',
      (a - a_nominal) * 1000, np.sqrt(ua**2 + ua_nominal**2) * 1000)
print('Original RMS residual (V):', np.sqrt(np.sum(residuals**2) / len(x)))
print('Reduced chi-squared, original:', np.sum((residuals/uI)**2)/(len(x)-len(popt)))

# plot fitting
x_fit = np.linspace(x0_guess - view_half_width, x0_guess + view_half_width, 3000)
plt.figure(figsize=(8, 5.5))
plt.errorbar(x, I, yerr=uI, fmt='o', color='navy', markersize=2,
             capsize=1, label='Measurements (background SD error bars)')

#plot method2
plt.plot(x_fit, single_model(x_fit, A, x0, a, background), color='darkorange', label='Method 2: curve_fit')

#plot method1
plt.plot(x_fit, single_model(x_fit, max(I)-B_background, x0_cursor, a_manual, B_background),
         color='purple', linestyle='--', label='Method 1: mean cursor width (simulation)')
plt.xlim(x0_guess - view_half_width, x0_guess + view_half_width)
plt.xlabel('Sensor position, x (m)')
plt.ylabel('Light intensity signal (V)')
plt.title('Single slit: nominal a = 0.08 mm')
plt.legend(fontsize=8)
plt.tight_layout()
plt.savefig('single_0p08_fit.png', dpi=300)

#plot residuals
plt.figure(figsize=(8, 4.8))
plt.errorbar(x, residuals, yerr=uI, fmt='o', markersize=2, capsize=1,
             color='navy', label='Residuals: data - curve_fit')
plt.axhline(0, color='darkorange', linestyle='--', label='Zero residual')
plt.xlim(x0_guess - view_half_width, x0_guess + view_half_width)
plt.xlabel('Sensor position, x (m)')
plt.ylabel('Residual: measured - model (V)')
plt.title('Single slit: nominal a = 0.08 mm')
plt.legend(fontsize=8)
plt.tight_layout()
plt.savefig('single_0p08_residuals.png', dpi=300)


# ===== Single slit 0.16 mm =====
print('\nSINGLE 0.16 mm')
gain = 10  
print('Sensor gain:', gain)

#import data
data = np.loadtxt('0.16signledata.txt', skiprows=2)
x, I = data[:, 0], data[:, 1]
x0_guess = -0.07005
view_half_width = 0.0035
a_nominal = 0.16e-3

# Background window, chosen away from fringes 
mask = (x > -0.02) & (x < -0.005)
I_background = I[mask]
B_background = np.sum(I_background) / len(I_background)
uI = np.sqrt(np.sum((I_background - B_background)**2)
             / (len(I_background) - 1))
print('Background window (m):', -0.02, -0.005)
print('Background mean (V):', B_background)
print('Estimated single-reading background noise uI (V):', uI)

# METHOD 1: calculate the mean width from the minima positions
x0_cursor = -0.07005
x_features = np.array([
    -0.07105, -0.07178, -0.07233, -0.07311,
    -0.06911, -0.06828, -0.06744, -0.06672
])
orders = np.array([1, 2, 3, 4, 1, 2, 3, 4])
l = abs(x_features - x0_cursor)

# adiffraction funtion
estimates = orders * wavelength * np.sqrt(L**2 + l**2) / l
a_manual = np.sum(estimates) / len(estimates)
print('Method 1: individual widths (mm):', estimates * 1000)
print('Method 1: mean width (mm):', a_manual * 1000)

# Original fit with a free CONSTANT background 
popt, pcov = curve_fit(single_model, x, I,
                       p0=[2.27, x0_guess, wavelength * L / 0.00085, B_background],
                       sigma=uI, absolute_sigma=True)
A, x0, a, background = popt
uA, ux0, ua_fit, ubackground = np.sqrt(np.diag(pcov))
ua = np.sqrt(ua_fit**2 + (a * uL / L)**2)
residuals = I - single_model(x, A, x0, a, background)

#calculation of slit width, separation and reduced chi-squared
print('Original a +/- u(a) (mm), fit + L:', a * 1000, ua * 1000)
print('Original fitted background +/- u (V):', background, ubackground)
print('Original a - nominal, combined uncertainty (mm):',
      (a - a_nominal) * 1000, np.sqrt(ua**2 + ua_nominal**2) * 1000)
print('Original RMS residual (V):', np.sqrt(np.sum(residuals**2) / len(x)))
print('Reduced chi-squared, original:', np.sum((residuals/uI)**2)/(len(x)-len(popt)))
print('Small formal errors do not include systematic model mismatch.')

# plot fitting
x_fit = np.linspace(x0_guess - view_half_width, x0_guess + view_half_width, 3000)
plt.figure(figsize=(8, 5.5))
plt.errorbar(x, I, yerr=uI, fmt='o', color='navy', markersize=2,
             capsize=1, label='Measurements (background SD error bars)')

#plot method 2
plt.plot(x_fit, single_model(x_fit, A, x0, a, background), color='darkorange', label='Method 2: curve_fit')

#plot methid 1
plt.plot(
    x_fit,
    single_model(
        x_fit, max(I) - B_background,
        x0_cursor, a_manual, B_background
    ),
    color='purple',
    linestyle='--',
    label='Method 1: mean width from minima (simulation)'
)
plt.xlim(x0_guess - view_half_width, x0_guess + view_half_width)
plt.xlabel('Sensor position, x (m)')
plt.ylabel('Light intensity signal (V)')
plt.title('Single slit: nominal a = 0.16 mm, gain x10')
plt.legend(fontsize=8)
plt.tight_layout()
plt.savefig('single_0p16_fit.png', dpi=300)

#plot residuals
plt.figure(figsize=(8, 4.8))
plt.errorbar(x, residuals, yerr=uI, fmt='o', markersize=2, capsize=1,
             color='navy', label='Residuals: data - curve_fit (V)')
plt.axhline(0, color='darkorange', linestyle='--', label='Zero residual')
plt.xlim(x0_guess - view_half_width, x0_guess + view_half_width)
plt.xlabel('Sensor position, x (m)')
plt.ylabel('Residual: measured - model (V)')
plt.title('Single slit: nominal a = 0.16 mm, gain x10')
plt.legend(fontsize=8)
plt.tight_layout()
plt.savefig('single_0p16_residuals.png', dpi=300)

plt.show()



# ==================== DOUBLE SLITS ====================

def double_model(x, A, x0, a, d, background):
    sin_theta = (x - x0) / np.sqrt(L**2 + (x - x0)**2)
    return (A * np.sinc(a * sin_theta / wavelength)**2
            * np.cos(np.pi * d * sin_theta / wavelength)**2 + background)


# ===== Double slit a=0.04 mm, d=0.25 mm =====
print('\nDOUBLE a=0.04 mm, d=0.25 mm')

#determine variables
L = 0.325
uL = 0.007
wavelength = 650e-9
a_nominal = 0.04e-3
d_nominal = 0.25e-3
gain = 100
sensor_aperture = 4
print('Gain, sensor aperture:', gain, sensor_aperture)

#improt data
data = np.loadtxt('a=0.04d=0.25.txt', skiprows=2)
x, I = data[:, 0], data[:, 1]
x0_cursor = 0.03461
view_half_width = 0.009

# Background mean and standard deviation of ONE intensity reading
mask = (x > 0.005) & (x < 0.02)
I_background = I[mask]
B_background = np.sum(I_background) / len(I_background)
uI = np.sqrt(np.sum((I_background-B_background)**2) / (len(I_background)-1))
print('Background mean, single-reading uI (V):', B_background, uI)

# METHOD 1: interference maxima from table
x_maxima = np.array([0.0335, 0.03406, 0.03517, 0.03572])
orders = np.array([2, 1, 1, 2])
l = abs(x_maxima-x0_cursor)
d_estimates = orders*wavelength*np.sqrt(L**2+l**2)/l
d_manual = np.sum(d_estimates)/len(d_estimates)

# First diffraction ENVELOPE minima
x_envelope = np.array([0.03133, 0.03794])
l_envelope = abs(x_envelope-x0_cursor)
a_estimates = wavelength*np.sqrt(L**2+l_envelope**2)/l_envelope
a_manual = np.sum(a_estimates)/len(a_estimates)
print('Method 1: individual d estimates (mm):', d_estimates*1000)
print('Method 1: mean d (mm):', d_manual*1000)
print('Method 1: envelope minima (m):', x_envelope)
print('Method 1: individual a estimates (mm):', a_estimates*1000)
print('Method 1: mean a (mm):', a_manual*1000)

# Propagate position uncertainties only when supplied; common x0 and L are shared.
g_l = -orders*wavelength*L**2/(l**2*np.sqrt(L**2+l**2))
g_L = orders*wavelength*L/(l*np.sqrt(L**2+l**2))
g_x0 = -g_l*(x_maxima-x0_cursor)/l
u_d_manual_L = abs(np.sum(g_L)/len(l))*uL
ga_l = -wavelength*L**2/(l_envelope**2*np.sqrt(L**2+l_envelope**2))
ga_L = wavelength*L/(l_envelope*np.sqrt(L**2+l_envelope**2))
ga_x0 = -ga_l*(x_envelope-x0_cursor)/l_envelope
u_a_manual_L = abs(np.sum(ga_L)/len(l_envelope))*uL

# Set separately: re-read envelope valleys can be less precise than cursor peaks.
ux_envelope = None
if ux_cursor is not None:
    u_d_manual = np.sqrt(ux_cursor**2*(np.sum(g_l**2)+np.sum(g_x0)**2)/len(l)**2
                         +u_d_manual_L**2)
    print('Method 1: u(d) (mm):', u_d_manual*1000)
else:
    print('Method 1: u(d) pending cursor position uncertainty.')
if ux_cursor is not None and ux_envelope is not None:
    u_a_manual = np.sqrt((ux_envelope**2*np.sum(ga_l**2)
                         +ux_cursor**2*np.sum(ga_x0)**2)/len(l_envelope)**2
                         +u_a_manual_L**2)
    print('Method 1: u(a) (mm):', u_a_manual*1000)
else:
    print('Method 1: u(a) pending centre and envelope position uncertainties.')

# METHOD 2: fit the full intensity data with a constant background parameter
popt, pcov = curve_fit(double_model, x, I,
    p0=[max(I)-B_background, x0_cursor, a_manual, d_manual, B_background],
    sigma=uI, absolute_sigma=True, maxfev=20000)
A, x0, a, d, background = popt
uA, ux0, ua_fit, ud_fit, ubackground = np.sqrt(np.diag(pcov))

# Positive widths/separations: the squared model is invariant under sign changes.
a = abs(a)
d = abs(d)
ua = np.sqrt(ua_fit**2+(a*uL/L)**2)
ud = np.sqrt(ud_fit**2+(d*uL/L)**2)
I_fitted = double_model(x, A, x0, a, d, background)
residuals = I-I_fitted

#Comparing the nominal slit width and separation, and calculate the reduced chi-squared
print('Method 2: a, u(a) (mm), fit + L:', a*1000, ua*1000)
print('Method 2: d, u(d) (mm), fit + L:', d*1000, ud*1000)
print('Fitted background, u(background) (V):', background, ubackground)
print('a - nominal, combined uncertainty (mm):', (a-a_nominal)*1000,
      np.sqrt(ua**2+ua_nominal**2)*1000)
print('d - nominal, combined uncertainty (mm):', (d-d_nominal)*1000,
      np.sqrt(ud**2+ud_nominal**2)*1000)
print('Reduced chi-squared:', np.sum((residuals/uI)**2)/(len(x)-len(popt)))

#figure: intensity error bars and TWO curves
x_fit = np.linspace(x0_cursor-view_half_width, x0_cursor+view_half_width, 4000)
plt.figure(figsize=(8, 5.5))
plt.errorbar(x, I, yerr=uI, fmt='o', color='navy', markersize=2,
             capsize=1, label='Measurements (background SD error bars)')

#plot method 2
plt.plot(x_fit, double_model(x_fit, A, x0, a, d, background),
         color='darkorange', label='Method 2: curve_fit')

#plot method 1
plt.plot(x_fit, double_model(x_fit, max(I)-B_background, x0_cursor,
                            a_manual, d_manual, B_background),
         color='purple', linestyle='--', label='Method 1: mean a and d (simulation)')
plt.xlim(x0_cursor-view_half_width, x0_cursor+view_half_width)
plt.xlabel('Sensor position, x (m)')
plt.ylabel('Light intensity signal (V)')
plt.title('Double slit: nominal a = 0.04 mm, d = 0.25 mm')
plt.legend(fontsize=8)
plt.tight_layout()
plt.savefig('double_a0p04_d0p25_fit.png', dpi=300)

#residual figure
plt.figure(figsize=(8, 4.8))
plt.errorbar(x, residuals, yerr=uI, fmt='o', color='navy', markersize=2,
             capsize=1, label='Residuals: data - curve_fit')
plt.axhline(0, color='darkorange', linestyle='--', label='Zero residual')
plt.xlim(x0_cursor-view_half_width, x0_cursor+view_half_width)
plt.xlabel('Sensor position, x (m)')
plt.ylabel('Residual: measured - model (V)')
plt.title('Double slit: nominal a = 0.04 mm, d = 0.25 mm')
plt.legend(fontsize=8)
plt.tight_layout()
plt.savefig('double_a0p04_d0p25_residuals.png', dpi=300)


# ===== Double slit a=0.04 mm, d=0.5 mm =====
print('\nDOUBLE a=0.04 mm, d=0.5 mm')

#determine varaibles
L = 0.325
uL = 0.007
wavelength = 650e-9
a_nominal = 0.04e-3
d_nominal = 0.5e-3
gain = 10
sensor_aperture = 4
print('Gain, sensor aperture:', gain, sensor_aperture)

#import data
data = np.loadtxt('a=0.04d=0.5.txt', skiprows=2)
x, I = data[:, 0], data[:, 1]
x0_cursor = -0.03683
view_half_width = 0.009

# Background mean and standard deviation of ONE intensity reading
mask = (x > -0.02) & (x < -0.005)
I_background = I[mask]
B_background = np.sum(I_background) / len(I_background)
uI = np.sqrt(np.sum((I_background-B_background)**2) / (len(I_background)-1))
print('Background mean, single-reading uI (V):', B_background, uI)

# METHOD 1: interference maxima from table
x_maxima = np.array([-0.03739, -0.03717, -0.03661, -0.03628])
orders = np.array([2, 1, 1, 2])
l = abs(x_maxima-x0_cursor)
d_estimates = orders*wavelength*np.sqrt(L**2+l**2)/l
d_manual = np.sum(d_estimates)/len(d_estimates)

# First diffraction ENVELOPE minima
x_envelope = np.array([-0.04033, -0.03389])
l_envelope = abs(x_envelope-x0_cursor)
a_estimates = wavelength*np.sqrt(L**2+l_envelope**2)/l_envelope
a_manual = np.sum(a_estimates)/len(a_estimates)
print('Method 1: individual d estimates (mm):', d_estimates*1000)
print('Method 1: mean d (mm):', d_manual*1000)
print('Method 1: envelope minima re-read from txt (m):', x_envelope)
print('Method 1: individual a estimates (mm):', a_estimates*1000)
print('Method 1: mean a (mm):', a_manual*1000)

# Propagate position uncertainties only when supplied; common x0 and L are shared.
g_l = -orders*wavelength*L**2/(l**2*np.sqrt(L**2+l**2))
g_L = orders*wavelength*L/(l*np.sqrt(L**2+l**2))
g_x0 = -g_l*(x_maxima-x0_cursor)/l
u_d_manual_L = abs(np.sum(g_L)/len(l))*uL
ga_l = -wavelength*L**2/(l_envelope**2*np.sqrt(L**2+l_envelope**2))
ga_L = wavelength*L/(l_envelope*np.sqrt(L**2+l_envelope**2))
ga_x0 = -ga_l*(x_envelope-x0_cursor)/l_envelope
u_a_manual_L = abs(np.sum(ga_L)/len(l_envelope))*uL\

# Set separately: re-read envelope valleys can be less precise than cursor peaks.
ux_envelope = None
if ux_cursor is not None:
    u_d_manual = np.sqrt(ux_cursor**2*(np.sum(g_l**2)+np.sum(g_x0)**2)/len(l)**2
                         +u_d_manual_L**2)
    print('Method 1: u(d) (mm):', u_d_manual*1000)
else:
    print('Method 1: u(d) pending cursor position uncertainty.')
if ux_cursor is not None and ux_envelope is not None:
    u_a_manual = np.sqrt((ux_envelope**2*np.sum(ga_l**2)
                         +ux_cursor**2*np.sum(ga_x0)**2)/len(l_envelope)**2
                         +u_a_manual_L**2)
    print('Method 1: u(a) (mm):', u_a_manual*1000)
else:
    print('Method 1: u(a) pending centre and envelope position uncertainties.')

# METHOD 2: fit the full intensity data with a constant background parameter
popt, pcov = curve_fit(double_model, x, I,
    p0=[max(I)-B_background, x0_cursor, a_manual, d_manual, B_background],
    sigma=uI, absolute_sigma=True, maxfev=20000)
A, x0, a, d, background = popt
uA, ux0, ua_fit, ud_fit, ubackground = np.sqrt(np.diag(pcov))

# Positive widths/separations: the squared model is invariant under sign changes.
a = abs(a)
d = abs(d)
ua = np.sqrt(ua_fit**2+(a*uL/L)**2)
ud = np.sqrt(ud_fit**2+(d*uL/L)**2)
I_fitted = double_model(x, A, x0, a, d, background)
residuals = I-I_fitted

#Comparing the nominal slit width and separation, and calculate the reduced chi-squared
print('Method 2: a, u(a) (mm), fit + L:', a*1000, ua*1000)
print('Method 2: d, u(d) (mm), fit + L:', d*1000, ud*1000)
print('Fitted background, u(background) (V):', background, ubackground)
print('a - nominal, combined uncertainty (mm):', (a-a_nominal)*1000,
      np.sqrt(ua**2+ua_nominal**2)*1000)
print('d - nominal, combined uncertainty (mm):', (d-d_nominal)*1000,
      np.sqrt(ud**2+ud_nominal**2)*1000)
print('Reduced chi-squared:', np.sum((residuals/uI)**2)/(len(x)-len(popt)))

#figure: intensity error bars and TWO curves
x_fit = np.linspace(x0_cursor-view_half_width, x0_cursor+view_half_width, 4000)
plt.figure(figsize=(8, 5.5))
plt.errorbar(x, I, yerr=uI, fmt='o', color='navy', markersize=2,
             capsize=1, label='Measurements (background SD error bars)')

#plot method 2
plt.plot(x_fit, double_model(x_fit, A, x0, a, d, background),
         color='darkorange', label='Method 2: curve_fit')

#plot method 1
plt.plot(x_fit, double_model(x_fit, max(I)-B_background, x0_cursor,
                            a_manual, d_manual, B_background),
         color='purple', linestyle='--', label='Method 1: mean a and d (simulation)')
plt.xlim(x0_cursor-view_half_width, x0_cursor+view_half_width)
plt.xlabel('Sensor position, x (m)')
plt.ylabel('Light intensity signal (V)')
plt.title('Double slit: nominal a = 0.04 mm, d = 0.5 mm')
plt.legend(fontsize=8)
plt.tight_layout()
plt.savefig('double_a0p04_d0p5_fit.png', dpi=300)

#residual figure
plt.figure(figsize=(8, 4.8))
plt.errorbar(x, residuals, yerr=uI, fmt='o', color='navy', markersize=2,
             capsize=1, label='Residuals: data - curve_fit')
plt.axhline(0, color='darkorange', linestyle='--', label='Zero residual')
plt.xlim(x0_cursor-view_half_width, x0_cursor+view_half_width)
plt.xlabel('Sensor position, x (m)')
plt.ylabel('Residual: measured - model (V)')
plt.title('Double slit: nominal a = 0.04 mm, d = 0.5 mm')
plt.legend(fontsize=8)
plt.tight_layout()
plt.savefig('double_a0p04_d0p5_residuals.png', dpi=300)


# ===== Double slit a=0.08 mm, d=0.25 mm =====
print('\nDOUBLE a=0.08 mm, d=0.25 mm')

#determine variables
L = 0.325
uL = 0.007
wavelength = 650e-9
a_nominal = 0.08e-3
d_nominal = 0.25e-3
gain = 10
sensor_aperture = 4
print('Gain, sensor aperture:', gain, sensor_aperture)

#import data
data = np.loadtxt('a=0.08d=0.25.txt', skiprows=2)
x, I = data[:, 0], data[:, 1]
x0_cursor = -0.04778
view_half_width = 0.009

# Background mean and standard deviation of ONE intensity reading
mask = (x > -0.02) & (x < -0.005)
I_background = I[mask]
B_background = np.sum(I_background) / len(I_background)
uI = np.sqrt(np.sum((I_background-B_background)**2) / (len(I_background)-1))
print('Background mean, single-reading uI (V):', B_background, uI)

# METHOD 1: interference maxima from table
x_maxima = np.array([-0.04889, -0.04833, -0.04722, -0.04661])
orders = np.array([2, 1, 1, 2])
l = abs(x_maxima-x0_cursor)
d_estimates = orders*wavelength*np.sqrt(L**2+l**2)/l
d_manual = np.sum(d_estimates)/len(d_estimates)

# First diffraction ENVELOPE minima
x_envelope = np.array([-0.04956, -0.046])
l_envelope = abs(x_envelope-x0_cursor)
a_estimates = wavelength*np.sqrt(L**2+l_envelope**2)/l_envelope
a_manual = np.sum(a_estimates)/len(a_estimates)
print('Method 1: individual d estimates (mm):', d_estimates*1000)
print('Method 1: mean d (mm):', d_manual*1000)
print('Method 1: envelope minima (m):', x_envelope)
print('Method 1: individual a estimates (mm):', a_estimates*1000)
print('Method 1: mean a (mm):', a_manual*1000)

# Propagate position uncertainties only when supplied; common x0 and L are shared.
g_l = -orders*wavelength*L**2/(l**2*np.sqrt(L**2+l**2))
g_L = orders*wavelength*L/(l*np.sqrt(L**2+l**2))
g_x0 = -g_l*(x_maxima-x0_cursor)/l
u_d_manual_L = abs(np.sum(g_L)/len(l))*uL
ga_l = -wavelength*L**2/(l_envelope**2*np.sqrt(L**2+l_envelope**2))
ga_L = wavelength*L/(l_envelope*np.sqrt(L**2+l_envelope**2))
ga_x0 = -ga_l*(x_envelope-x0_cursor)/l_envelope
u_a_manual_L = abs(np.sum(ga_L)/len(l_envelope))*uL

# Set separately: re-read envelope valleys can be less precise than cursor peaks.
ux_envelope = None
if ux_cursor is not None:
    u_d_manual = np.sqrt(ux_cursor**2*(np.sum(g_l**2)+np.sum(g_x0)**2)/len(l)**2
                         +u_d_manual_L**2)
    print('Method 1: u(d) (mm):', u_d_manual*1000)
else:
    print('Method 1: u(d) pending cursor position uncertainty.')
if ux_cursor is not None and ux_envelope is not None:
    u_a_manual = np.sqrt((ux_envelope**2*np.sum(ga_l**2)
                         +ux_cursor**2*np.sum(ga_x0)**2)/len(l_envelope)**2
                         +u_a_manual_L**2)
    print('Method 1: u(a) (mm):', u_a_manual*1000)
else:
    print('Method 1: u(a) pending centre and envelope position uncertainties.')

# METHOD 2: fit the full intensity data with a constant background parameter
popt, pcov = curve_fit(double_model, x, I,
    p0=[max(I)-B_background, x0_cursor, a_manual, d_manual, B_background],
    sigma=uI, absolute_sigma=True, maxfev=20000)
A, x0, a, d, background = popt
uA, ux0, ua_fit, ud_fit, ubackground = np.sqrt(np.diag(pcov))

# Positive widths/separations: the squared model is invariant under sign changes.
a = abs(a)
d = abs(d)
ua = np.sqrt(ua_fit**2+(a*uL/L)**2)
ud = np.sqrt(ud_fit**2+(d*uL/L)**2)
I_fitted = double_model(x, A, x0, a, d, background)
residuals = I-I_fitted

##Comparing the nominal slit width and separation, and calculate the reduced chi-squared
print('Method 2: a, u(a) (mm), fit + L:', a*1000, ua*1000)
print('Method 2: d, u(d) (mm), fit + L:', d*1000, ud*1000)
print('Fitted background, u(background) (V):', background, ubackground)
print('a - nominal, combined uncertainty (mm):', (a-a_nominal)*1000,
      np.sqrt(ua**2+ua_nominal**2)*1000)
print('d - nominal, combined uncertainty (mm):', (d-d_nominal)*1000,
      np.sqrt(ud**2+ud_nominal**2)*1000)
print('Reduced chi-squared:', np.sum((residuals/uI)**2)/(len(x)-len(popt)))

#figure: intensity error bars and TWO curves
x_fit = np.linspace(x0_cursor-view_half_width, x0_cursor+view_half_width, 4000)
plt.figure(figsize=(8, 5.5))
plt.errorbar(x, I, yerr=uI, fmt='o', color='navy', markersize=2,
             capsize=1, label='Measurements (background SD error bars)')

#plot method 2
plt.plot(x_fit, double_model(x_fit, A, x0, a, d, background),
         color='darkorange', label='Method 2: curve_fit')

#plot method 1
plt.plot(x_fit, double_model(x_fit, max(I)-B_background, x0_cursor,
                            a_manual, d_manual, B_background),
         color='purple', linestyle='--', label='Method 1: mean a and d (simulation)')
plt.xlim(x0_cursor-view_half_width, x0_cursor+view_half_width)
plt.xlabel('Sensor position, x (m)')
plt.ylabel('Light intensity signal (V)')
plt.title('Double slit: nominal a = 0.08 mm, d = 0.25 mm')
plt.legend(fontsize=8)
plt.tight_layout()
plt.savefig('double_a0p08_d0p25_fit.png', dpi=300)

#residual figure
plt.figure(figsize=(8, 4.8))
plt.errorbar(x, residuals, yerr=uI, fmt='o', color='navy', markersize=2,
             capsize=1, label='Residuals: data - curve_fit')
plt.axhline(0, color='darkorange', linestyle='--', label='Zero residual')
plt.xlim(x0_cursor-view_half_width, x0_cursor+view_half_width)
plt.xlabel('Sensor position, x (m)')
plt.ylabel('Residual: measured - model (V)')
plt.title('Double slit: nominal a = 0.08 mm, d = 0.25 mm')
plt.legend(fontsize=8)
plt.tight_layout()
plt.savefig('double_a0p08_d0p25_residuals.png', dpi=300)

plt.show()

