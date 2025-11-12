import numpy as np
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(subplot_kw={"projection": "3d"})
        from numba import jit
        
        A=0.3       #for BH is 0.4
        m=1
        sigma=5.35
        
        sgm=0.01
        
        r0=0
        r_max=30
        Nr=3000
        R, dr=np.linspace(r0, r_max, Nr+1, retstep=True)
        
        tmin=0
        tmax=100       #for BH run for 60
        CFL = 0.3
        dt=CFL*dr
        Nt=int((tmax-tmin)/dt)
        T=np.linspace(tmin, tmax, Nt+1)
        
        @jit
        def S(a, r):
            if r ==0:
                return 0
            else:
                return (a*(1-a**2))/(2*r) + A**2 * np.exp(-2*r**2/sigma**2)*a*r/4 * (4*r**2 / sigma**4 + a**2 * m**2)
        @jit
        def derivative_alpha(alpha, r, a, da):
            if r ==0:
                return 0
            else:
                return alpha*(da/a + (a**2-1)/r -r * a**2 * 0.5 * m**2 *A**2 * np.exp(-2*r**2/sigma**2))
        @jit
        def initial_a():
            a=[1]
            dra=[0]
            for i in range(0, Nr):
                m1=S(a[-1], R[i])*dr
                m2=S(a[-1] + 0.5*m1, R[i]+0.5*dr)*dr
                m3=S(a[-1] + 0.5*m2, R[i]+0.5*dr)*dr
                m4=S(a[-1] + m3, R[i]+dr)*dr
                dra.append((m1+2*m2+2*m3+m4)/(dr*6))
                a_next=a[-1]+(m1+2*m2+2*m3+m4)/6
                a.append(a_next)
            return a, dra
        
        @jit
        def initial_alpha(r):
            revrad=r[::-1] # reversed radius from 30 to 0
            rev_a = initialA[::-1]
            rev_da=a_derivatives[::-1]
        
            alpha=[1/initialA[-1]]
            alpha_step=[]
            for i in range(0, Nr):
                m1=derivative_alpha(alpha[-1], revrad[i], rev_a[i], rev_da[i])*dr
                m2=derivative_alpha(alpha[-1] + 0.5*m1, revrad[i]-0.5*dr, (rev_a[i]+rev_a[i+1])/2, (rev_da[i]+rev_da[i+1])/2)*dr
                m3=derivative_alpha(alpha[-1] + 0.5*m2, revrad[i]-0.5*dr, (rev_a[i]+rev_a[i+1])/2, (rev_da[i]+rev_da[i+1])/2)*dr
                m4=derivative_alpha(alpha[-1] + m3, revrad[i]-dr, rev_a[i+1], rev_da[i+1])*dr
                d_alpha=(m1+2*m2+2*m3+m4)/6
                alpha_next=alpha[-1]-d_alpha
                alpha.append(alpha_next)
                alpha_step.append(d_alpha/dr)
            alpha_step.append(0)
            reversed_alpha=alpha[::-1]
            reversed_step=alpha_step[::-1]
            return reversed_alpha, reversed_step
        
        
        #recalling initial a and alpha values
        
        initialA, dra = initial_a()
        initialA=np.asarray(initialA)
        a_derivatives=np.asarray(dra)
        
        alpha, alpha_step=initial_alpha(R)
        initial_Alpha=np.asarray(alpha)
        alpha_step=np.array(alpha_step)
        alpha_squared=initial_Alpha**2
        
        #Initial data evolution derivatives
        @jit
        def a_derivative(a, r, phi, pi, psi):
            if r ==0:
                return 0
            else:
                return a*((1-a**2)/(2*r) + r/4 * (psi**2 + pi**2 + a**2 * m**2 * phi**2))
        @jit
        def alpha_derivative(alpha, r, a, da, phi):
            if r ==0:
                return 0
            else:
                return alpha*(da/a + (a**2-1)/r - 0.5 * r * a**2 * m**2 * phi**2)
        
        #Initial data RK
        @jit
        def a_RK(r, phi, pi, psi, dphi, dpi, dpsi):
            a=[1]
            derivatives=[0]
            for i in range(Nr):
                k1=a_derivative(a[i], r[i], phi[i], pi[i], psi[i])*dr
                k2=a_derivative(a[i] + 0.5*k1, r[i] + 0.5*dr, phi[i] + 0.5*dphi[i], pi[i] + 0.5*dpi[i], psi[i] + 0.5*dpsi[i])*dr
                k3=a_derivative(a[i] + 0.5*k2, r[i] + 0.5*dr, phi[i] + 0.5*dphi[i], pi[i] + 0.5*dpi[i], psi[i] + 0.5*dpsi[i])*dr
                k4=a_derivative(a[i] + k3, r[i] + dr, phi[i] + dphi[i], pi[i] + dpi[i], psi[i] + dpsi[i])*dr
                RK=(k1 + 2*k2 + 2*k3 + k4)/6
                derivatives.append(RK)
                a.append(a[i] +RK)
        
            return a, derivatives
        @jit
        def alpha_RK(a, da, r, phi, dphi):
            alpha = [1 / a[-1]]
            dalpha = [0]
        
            for i in range(Nr - 1, -1, -1):  # Iterate from Nr to 0
                k1 = alpha_derivative(alpha[-1], r[i], a[i], da[i], phi[i]) * dr
                k2 = alpha_derivative(alpha[-1] + 0.5 * k1, r[i] - 0.5 * dr, a[i] + 0.5 * da[i], (da[i] + da[i + 1]) / 2, phi[i] + 0.5 * dphi[i]) * dr
                k3 = alpha_derivative(alpha[-1] + 0.5 * k2, r[i] - 0.5 * dr, a[i] + 0.5 * da[i], (da[i] + da[i + 1]) / 2, phi[i] + 0.5 * dphi[i]) * dr
                k4 = alpha_derivative(alpha[-1] + k3, r[i - 1], a[i + 1], da[i + 1], phi[i + 1]) * dr
                RK = (k1 + 2 * k2 + 2 * k3 + k4) / 6
                alpha.append(alpha[-1] - RK)
                dalpha.append(RK / dr)
        
            alpha = alpha[::-1]  # Reverse the final result
            derivatives = dalpha[::-1]
            return np.array(alpha), np.array(derivatives)
        
        #Initial values for t=0
        
        def initial_phi(r):
            return A*np.exp(-r**2/sigma**2)
        
        def initial_psi(r):
            return -r*2 / sigma**2 * A * np.exp(-r**2/sigma**2)
        
        Phi=np.array(initial_phi(R))
        
        Psi=np.array(initial_psi(R))
        
        Pi=np.zeros(len(R))
        
        #Equations (26) - (28) in Guzman's article
        
        def phi_derivative(alpha, a, pi):
            return alpha/a * pi
        
        def pi_derivative(a, r, alpha, psi, phi):
            free_member=a*alpha*phi
            
            dr3=np.zeros(len(Pi))
            p=1/(2*dr)
            dr3[0]=0
            dr3[1:-1] = 1/r[1:-1]**2 * p*(r[2:]**2*alpha[2:] *psi[2:]/a[2:] - r[:-2]**2*alpha[:-2] *psi[:-2]/a[:-2])
            dr3[-1] = 1/r[-1]**2 * 2*p*(- r[-2]**2*alpha[-2] *psi[-2]/a[-2] + r[-1]**2*alpha[-1] *psi[-1]/a[-1])
            dr3 -= free_member
            return dr3
        
        def psi_derivative(alpha, a, pi):
            p=1/(2*dr)
            dpsi=np.zeros(len(Psi))
            dpsi[0]=2*p*(alpha[1]*pi[1]/a[1] - alpha[0]*pi[0]/a[0])
            dpsi[1:-1]=p*(alpha[2:]*pi[2:]/a[2:] - alpha[:-2]*pi[:-2]/a[:-2])
            dpsi[-1]=-2*p*(alpha[-2]*pi[-2]/a[-2] - alpha[-1]*pi[-1]/a[-1])
            return dpsi
        
        @jit
        def dissipation(u):
            q=np.zeros(len(u))
            q[0] = sgm*(u[3]-3*u[2]+3*u[1]-u[0])*48/(59*64*dr)
            q[1] = sgm*(u[4]-6*u[3] + 12*u[2]-10*u[1] + 3*u[0])*48/(43*64*dr)
            q[2] = sgm*(u[5]-6*u[4] + 15*u[3]-19*u[2] + 12*u[1] - 3*u[0])*48/(49*64*dr)
        
            q[-1] = sgm*(u[-4]-3*u[-3]+3*u[-2]-u[-1])*48/(59*64*dr)
            q[-2] = sgm*(u[-5]-6*u[-4] + 12*u[-3]-10*u[-2] + 3*u[-1])*48/(43*64*dr)
            q[-3] = sgm*(u[-6]-6*u[-5] + 15*u[-4]-19*u[-3] + 12*u[-2] - 3*u[-1])*48/(49*64*dr)
        
            q[3:-3] = sgm*(u[6:] - 6*u[5:-1] + 15*u[4:-2] - 20*u[3:-3] + 15*u[2:-4] - 6*u[1:-5] + u[:-6])/(64*dr)
        
            return q
            
        
        #Runge-Kutta for each function
        
        def RK(a, r, alpha, phi, pi, psi, da, dalpha):
            da=np.asarray(da)
            #k is for phi, m for pi and n for psi
            #dissipation goes as qxyz
            k1=phi_derivative(alpha, a, pi)*dt
            m1=pi_derivative(a, r, alpha, psi, phi)*dt
            n1=psi_derivative(alpha, a, pi)*dt
        
            q1=dissipation(phi)
            q2=dissipation(pi)
            q3=dissipation(psi)
            k1= k1+q1
            m1=m1+q2
            n1=n1+q3
        
            k2=phi_derivative(alpha + 0.5*dalpha, a + 0.5*da, pi + 0.5*m1)*dt
            m2=pi_derivative(a + 0.5*da, r + 0.5*dr, alpha + 0.5*dalpha, psi + 0.5*n1, phi + 0.5*k1)*dt
            n2=psi_derivative(alpha + 0.5*dalpha, a + 0.5*da, pi + 0.5*m1)*dt
        
            x1=dissipation(phi+0.5*k1)
            x2=dissipation(pi+0.5*m1)
            x3=dissipation(psi+0.5*m1)
            k2= k2+x1
            m2=m2+x2
            n2=n2+x3
        
            k3=phi_derivative(alpha + 0.5*dalpha, a + 0.5*da, pi + 0.5*m2)*dt
            m3=pi_derivative(a + 0.5*da, r + 0.5*dr, alpha + 0.5*dalpha, psi + 0.5*n2, phi + 0.5*k2)*dt
            n3=psi_derivative(alpha + 0.5*dalpha, a + 0.5*da, pi + 0.5*m2)*dt
        
            y1=dissipation(phi+0.5*k2)
            y2=dissipation(pi+0.5*m2)
            y3=dissipation(psi+0.5*n2)
            k3=k3+y1
            m3=m3+y2
            n3=n3+y3
        
            k4=phi_derivative(alpha + dalpha, a + da, pi + m3)*dt
            m4=pi_derivative(a + da, r + dr, alpha + dalpha, psi + n3, phi + k3)*dt
            n4=psi_derivative(alpha + dalpha, a + da, pi + m3)*dt
        
            z1=dissipation(phi+k3)
            z2=dissipation(pi+m3)
            z3=dissipation(psi+n3)
            k4=k4+z1
            m4=m4+z2
            n4=n4+z3
        
            dphi=(k1 + 2*k2 + 2*k3 + k4)/6
            dpi=(m1 + 2*m2 + 2*m3 + m4)/6
            dpsi=(n1 + 2*n2 + 2*n3 + n4)/6
        
            return dphi, dpi, dpsi
        
        #Ricci scalar:
        def ricci_scalar(r, a, alpha, dra, dralpha, dta, ddta, dtalpha):
            ddralpha=np.zeros(len(dralpha))
            ddralpha[0]=(dralpha[1] - dralpha[0])/dr
            ddralpha[1:-1] = (dralpha[2:] - dralpha[:-2])/(2*dr)
            ddralpha[-1] = (dralpha[-2] - dralpha[-1])/dr
        
            multiplier=2/(r**2 * a**3 * alpha**3)
            first_term = - a*alpha**3
            second_term = a**3 * alpha**3
            third_term = 2*r*alpha**3 * dra
            fourth_term = - 2*a*r*alpha**2*dralpha
            fifth_term = r**2 * alpha**2 * dra * dralpha
            sixth_term= - a*r**2 * ddralpha
            seventh_term = - a**2 * r**2 * dta *dtalpha
            eigth_term = a**2 * r**2 * alpha * ddta
            ricci= multiplier*(first_term + second_term + third_term + fourth_term + fifth_term + sixth_term + seventh_term + eigth_term)
            ricci[0] = np.nan
            return ricci
        
        
        plotted_a= initialA
        A_current= initialA
        ricci_trace= np.ones(len(R))
        
        plotted_alpha=initial_Alpha
        Alpha = initial_Alpha #redefining name
        plot_phi = Phi
        
        momentum_constraint_norm=[np.nan]
        dta = np.zeros(len(R))
        for i in range(Nt):
            momentum_constraint=0.5*R*Alpha*Psi*Pi
            dphi, dpi, dpsi = RK(A_current, R, Alpha, Phi, Pi, Psi, a_derivatives, alpha_step)
            Phi+=dphi
            Pi += dpi
            Pi[-1]=-dt/R[-1] * (R[-1]*Pi[-1] - R[-2]*Pi[-2])/dr +Pi[-1]-dpi[-1]
            Psi += dpsi
            Psi[-1]= -Pi[-1] - Phi[-1]/R[-1]
            a_new, dra= a_RK(R, Phi, Pi, Psi, dphi, dpi, dpsi)
            a_new=np.asarray(a_new)
            a_derivatives=np.array(dra)
            dta2= a_new - A_current #current loop time diff, dta previous loop
            normarray=dta2-momentum_constraint
            normarray=normarray**2
            norm=sum(normarray)/len(normarray)
            squared_norm=np.sqrt(norm)
            momentum_constraint_norm.append(squared_norm)
            alpha_new, dralpha = alpha_RK(a_new, a_derivatives, R, Phi, dphi)
            Ricci_scalar = ricci_scalar(R, a_new, alpha_new, a_derivatives, dralpha, dta2, dta2-dta, alpha_new-Alpha)
            if i%50 == 0: #save every 50 steps
                print(i)
                plotted_a = np.vstack((plotted_a, a_new))
                plotted_alpha = np.vstack((plotted_alpha, alpha_new))
                ricci_trace = np.vstack((ricci_trace, Ricci_scalar))
                plot_phi=np.vstack((plot_phi, Phi))
            dta=dta2
            A_current=a_new
            Alpha=np.array(alpha_new)
            alpha_step=np.array(dralpha)
        
        np.save('plot_a_array.npy', plotted_a)
        np.save('plot_alpha_array.npy', plotted_alpha)
        np.save('momentum_constraint.npy', momentum_constraint_norm)
        np.save('phi_evolution.npy', plot_phi)
        np.save('ricci_scalar.npy', ricci_trace)
